"""Plan 0: training-free SHARP + Zero123++ object side completion.

Steps
 1. SHARP(input) -> scene Gaussians G0 (metric, OpenCV camera frame).
 2. rembg -> object mask; object front-surface Gaussians in G0.
 3. Zero123++ v1.2 -> 6 views of the object (azimuth 30..330 relative, elevation 20/-10 absolute).
 4. SHARP(each view) -> per-view object Gaussians.
 5. Align each view into the input camera frame: known rotation, scale from object height,
    center = front-surface center pushed back by k * half-width. Azimuth sign and k are
    picked by matching the 30/330 deg views to the input's visible surface.
    Input elevation is searched too; k is then re-picked by ring closure over all 6 views.
 6. Constrained joint ICP: per view, yaw about the object's vertical axis + translation +
    bounded scale, against the input surface and both azimuth neighbours (3 rounds).
 7. Per-view color transfer to the input object's colors.
 8. Merge: keep only generated Gaussians hidden behind the input's visible object surface,
    so everything the photo shows stays untouched; each surface point is taken from the one
    view that faces it most, and generated points within 3% of the object height of the
    input's visible surface are dropped (they duplicate it and poke out in nearby views).

Usage: python complete_object.py IMAGE CKPT OUT_DIR [--input-elev DEG] [--steps N] [--focal-px F]
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from sharp.cli.predict import predict_image
from sharp.models import PredictorParams, create_predictor
from sharp.utils import io
from sharp.utils.gaussians import Gaussians3D, apply_transform, save_ply

from splat_preview import render

DEV = torch.device("cuda")
AZIMUTHS = [30, 90, 150, 210, 270, 330]  # relative to input view
ELEVATIONS = [20, -10, 20, -10, 20, -10]  # absolute
ZP_FOV_DEG = 30.0


# ---------------------------------------------------------------- helpers
def subset(g: Gaussians3D, m: torch.Tensor) -> Gaussians3D:
    return Gaussians3D(*(t[:, m] for t in g))


def concat(gs: list[Gaussians3D]) -> Gaussians3D:
    return Gaussians3D(*(torch.cat(ts, dim=1) for ts in zip(*gs)))


def object_mask(rgb: np.ndarray, session) -> np.ndarray:
    """Largest connected foreground component from rembg, as bool HxW."""
    import rembg

    alpha = np.asarray(rembg.remove(Image.fromarray(rgb), session=session, only_mask=True))
    lab, n = ndimage.label(alpha > 127)
    if n == 0:
        raise RuntimeError("rembg found no foreground object")
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def project(xyz: torch.Tensor, f_px: float, w: int, h: int):
    z = xyz[:, 2].clamp(min=1e-4)
    u = (f_px * xyz[:, 0] / z + w / 2).long()
    v = (f_px * xyz[:, 1] / z + h / 2).long()
    inb = (xyz[:, 2] > 1e-4) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u.clamp(0, w - 1), v.clamp(0, h - 1), inb


def front_depth_map(xyz, f_px, w, h, cell=4):
    """Per-cell min depth (coarse z-buffer) of the given points."""
    u, v, inb = project(xyz, f_px, w, h)
    gw, gh = (w + cell - 1) // cell, (h + cell - 1) // cell
    idx = (v // cell) * gw + (u // cell)
    zb = torch.full((gw * gh,), float("inf"), device=xyz.device)
    zb.scatter_reduce_(0, idx[inb], xyz[inb, 2], reduce="amin")
    return zb, (gw, cell)


def lookup(zb, grid, xyz, f_px, w, h):
    gw, cell = grid
    u, v, inb = project(xyz, f_px, w, h)
    return zb[(v // cell) * gw + (u // cell)], u, v, inb


def object_front(g: Gaussians3D, mask: np.ndarray, f_px: float, tol: float = 0.06):
    """Bool mask over Gaussians: inside object mask and on (near) the visible front surface."""
    h, w = mask.shape
    xyz = g.mean_vectors[0]
    m_t = torch.from_numpy(mask).to(xyz.device)
    u, v, inb = project(xyz, f_px, w, h)
    in_mask = inb & m_t[v, u] & (g.opacities[0] > 0.1)
    zb, grid = front_depth_map(xyz[in_mask], f_px, w, h)
    zf, *_ = lookup(zb, grid, xyz, f_px, w, h)
    med = xyz[in_mask, 2].median()
    return in_mask & (xyz[:, 2] <= zf + tol * med)


def object_stats(xyz: torch.Tensor):
    """Front-surface center (x, y), median front depth, half-width, height."""
    q = torch.quantile(xyz[torch.randperm(len(xyz))[:200_000]], torch.tensor([0.05, 0.5, 0.95], device=xyz.device), dim=0)
    lo, med, hi = q
    return dict(
        cx=med[0], cy=(lo[1] + hi[1]) / 2, zf=med[2], half_w=(hi[0] - lo[0]) / 2, height=hi[1] - lo[1]
    )


def cam_to_obj_rotation(az_deg: float, el_deg: float) -> torch.Tensor:
    """world(object frame)-from-camera rotation for a camera orbiting at (az, el).

    Object frame = input camera axes (OpenCV: x right, y down, z forward) at elevation 0.
    Positive elevation = camera above the object looking down.
    """
    a, e = math.radians(az_deg), math.radians(el_deg)
    p = torch.tensor([math.sin(a) * math.cos(e) * -1.0, -math.sin(e), -math.cos(a) * math.cos(e)])
    # p is camera position direction; azimuth rotates about the vertical (y) axis.
    f = -p / p.norm()
    down = torch.tensor([0.0, 1.0, 0.0])
    r = torch.linalg.cross(down, f)
    r = r / r.norm()
    d = torch.linalg.cross(f, r)
    return torch.stack([r, d, f], dim=1)


def initial_transform(st: dict, st0: dict, k: float, az: float, el: float, el0: float):
    """Coarse similarity (3x4) view-camera frame -> object frame -> input-camera frame, plus object center c0.

    Rotation from the known Zero123++ pose, scale from object height, center = front-surface
    center pushed back by k * half-width.
    """
    s = st0["height"] / st["height"]
    c = torch.stack([st["cx"], st["cy"], st["zf"] + k * st["half_w"]])
    c0 = torch.stack([st0["cx"], st0["cy"], st0["zf"] + k * st0["half_w"]])
    r_v = cam_to_obj_rotation(az, el).to(DEV)
    r_0 = cam_to_obj_rotation(0.0, el0).to(DEV)
    lin = r_0.T @ r_v * s
    off = c0 - lin @ c
    return torch.cat([lin, off[:, None]], dim=1), c0


# ---------------------------------------------------------------- ICP refinement
def compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """3x4 affine a∘b."""
    return torch.cat([a[:, :3] @ b[:, :3], (a[:, :3] @ b[:, 3] + a[:, 3])[:, None]], dim=1)


def invert(a: torch.Tensor) -> torch.Tensor:
    inv = torch.linalg.inv(a[:, :3])
    return torch.cat([inv, (-inv @ a[:, 3])[:, None]], dim=1)


def apply_np(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ m[:, :3].T + m[:, 3]


def yaw_procrustes(p: np.ndarray, q: np.ndarray, c: np.ndarray, up: np.ndarray, max_scale_dev: float):
    """Best x -> c + s R(theta) (x - c) + t mapping p onto q, with R a rotation about `up` through c only."""
    e1 = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    pp, qq = p - c, q - c
    mp, mq = pp.mean(0), qq.mean(0)
    p0, q0 = pp - mp, qq - mq
    a, b, a2, b2 = p0 @ e1, p0 @ e2, q0 @ e1, q0 @ e2
    th = math.atan2(float((a * b2 - b * a2).sum()), float((a * a2 + b * b2).sum()))
    k = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
    r = np.eye(3) + math.sin(th) * k + (1 - math.cos(th)) * k @ k  # Rodrigues
    s = float(np.clip((q0 * (p0 @ r.T)).sum() / (p0**2).sum(), 1 - max_scale_dev, 1 + max_scale_dev))
    t = mq - s * r @ mp
    return np.concatenate([s * r, (c - s * r @ c + t)[:, None]], axis=1)


def constrained_icp(src, ref, c, up, tau0, tau1, iters=20, max_scale_dev=0.05):
    """Trimmed ICP with yaw-about-object-axis + translation + bounded scale (partial overlap)."""
    tree = cKDTree(ref)
    m = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)
    for it in range(iters):
        tau = tau0 * (tau1 / tau0) ** (it / max(1, iters - 1))
        cur = apply_np(m, src)
        dist, j = tree.query(cur, distance_upper_bound=tau)
        ok = np.isfinite(dist)
        if ok.sum() < 300:
            break
        step = yaw_procrustes(cur[ok], ref[j[ok]], c, up, 0.02)
        m = np.concatenate([step[:, :3] @ m[:, :3], (step[:, :3] @ m[:, 3] + step[:, 3])[:, None]], axis=1)
        s_tot = np.cbrt(np.linalg.det(m[:, :3]))
        if abs(s_tot - 1) > max_scale_dev:  # keep cumulative scale bounded
            fix = np.clip(s_tot, 1 - max_scale_dev, 1 + max_scale_dev) / s_tot
            m = np.concatenate([fix * m[:, :3], (fix * (m[:, 3] - c) + c)[:, None]], axis=1)  # rescale about c
    return m


def overlap_stats(p: np.ndarray, q: np.ndarray, tau: float):
    """Median NN distance of p->q pairs closer than tau, and fraction of p that overlaps q."""
    dist, _ = cKDTree(q).query(p, distance_upper_bound=tau)
    ok = np.isfinite(dist)
    return (float(np.median(dist[ok])) if ok.any() else float("nan")), float(ok.mean())


def sample(x: torch.Tensor, n: int) -> np.ndarray:
    return x[torch.randperm(len(x), device=x.device)[:n]].cpu().numpy()


def joint_refine(view_objs, transforms, ref0, c0, up, height, rounds=3):
    """Multi-round joint registration: every round, each view is aligned (constrained ICP) to the
    input's visible surface plus its two azimuth neighbours, all updated together (no drift chain)."""
    srcs = [sample(g.mean_vectors[0], 15_000) for g in view_objs]
    ts = [t.cpu().numpy() for t in transforms]
    c, u = c0.cpu().numpy(), up.cpu().numpy()
    for r in range(rounds):
        cur = [apply_np(t, s) for t, s in zip(ts, srcs)]
        new = []
        for i in range(6):
            ref = np.concatenate([ref0, cur[(i - 1) % 6][::2], cur[(i + 1) % 6][::2]])
            corr = constrained_icp(cur[i], ref, c, u, tau0=(0.12 if r == 0 else 0.05) * height, tau1=0.02 * height)
            new.append(np.concatenate([corr[:, :3] @ ts[i][:, :3], (corr[:, :3] @ ts[i][:, 3] + corr[:, 3])[:, None]], axis=1))
        ts = new
    return [torch.from_numpy(t).float().to(DEV) for t in ts]


def consistency_report(view_objs, transforms, ref0, height, tag):
    """Neighbouring-view and view-vs-input agreement (lower residual / higher overlap = better)."""
    pts = []
    for g, m in zip(view_objs, transforms):
        p = sample(g.mean_vectors[0], 15_000)
        m = m.cpu().numpy()
        pts.append(p @ m[:, :3].T + m[:, 3])
    tau = 0.05 * height
    rows = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]:
        rows.append(overlap_stats(pts[i], pts[j], tau))
    near = [overlap_stats(ref0, pts[i], tau) for i in (0, 5)]
    res = np.mean([r[0] for r in rows]) * 1000
    ov = np.mean([r[1] for r in rows]) * 100
    res0 = np.mean([r[0] for r in near]) * 1000
    print(f"    [{tag}] neighbour views: residual {res:.2f} mm, overlap {ov:.1f}% | input vs ±30°: residual {res0:.2f} mm")
    return dict(neighbour_residual_mm=res, neighbour_overlap_pct=ov, input_residual_mm=res0)


# ---------------------------------------------------------------- merge
def match_colors(view_objs, ref_colors: torch.Tensor):
    """Per-view, per-channel mean/std transfer (linear RGB) to the input object's visible colors.
    Zero123++ views come out brighter and flatter-lit than the photo; without this the generated
    sides read as a separate object."""
    mu_r, sd_r = ref_colors.mean(0), ref_colors.std(0)
    out = []
    for g in view_objs:
        col = g.colors[0]
        mu_s, sd_s = col.mean(0), col.std(0).clamp(min=1e-4)
        new = ((col - mu_s) / sd_s * sd_r + mu_r).clamp(0, 1)
        out.append(g._replace(colors=new[None]))
    return out


def merge(g0, front0, mask0, f0, view_objs, transforms, c0, up, half_w, partition: bool, dedup_dist: float = 0.0):
    """Add generated Gaussians hidden behind the input's visible object surface.

    partition=True: each hidden Gaussian is kept only by the view whose camera faces it most
    directly (direction around the object's vertical axis), so overlapping views never
    contribute the same surface twice.
    dedup_dist > 0: drop generated Gaussians closer than this to the input's visible surface. The
    input already shows that surface; a slightly offset generated copy of it pokes out past the
    silhouette in nearby views (WildRGB-D cup, 15°: LPIPS 0.288 -> 0.258 with 3% of object height).
    """
    h0, w0 = mask0.shape
    m0 = torch.from_numpy(ndimage.binary_erosion(mask0, iterations=2)).to(DEV)
    zb, grid_ = front_depth_map(g0.mean_vectors[0, front0], f0, w0, h0)
    margin = 0.05 * half_w

    def horiz_dir(x):
        d = x - c0
        d = d - (d @ up)[..., None] * up  # drop the component along the object's vertical axis
        return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    cam_dirs = torch.stack([horiz_dir(m[:, 3]) for m in transforms])  # camera centers = image of origin
    tree = cKDTree(g0.mean_vectors[0, front0].cpu().numpy()) if dedup_dist > 0 else None
    added = []
    for i, (g, m) in enumerate(zip(view_objs, transforms)):
        go = apply_transform(g, m)
        xyz = go.mean_vectors[0]
        zf, u, v, inb = lookup(zb, grid_, xyz, f0, w0, h0)
        keep = inb & m0[v, u] & (xyz[:, 2] > zf + margin)
        if partition:
            keep &= (horiz_dir(xyz) @ cam_dirs.T).argmax(dim=1) == i
        if tree is not None:
            dist, _ = tree.query(xyz.cpu().numpy(), distance_upper_bound=dedup_dist)
            keep &= torch.from_numpy(~np.isfinite(dist)).to(DEV)
        added.append(subset(go, keep))
    return concat([g0] + added), [int(a.mean_vectors.shape[1]) for a in added]


# ---------------------------------------------------------------- stage 1: generation (cached)
class HalfPrecisionSharp(torch.nn.Module):
    """Run the SHARP network under fp16 autocast (peak VRAM 6.9 -> 4.7 GB on a 1536^2 input) and
    return fp32 Gaussians. Measured vs fp32 on the mug image: position diff median 0.06% of depth.
    Falls back to fp32 if fp16 produces non-finite values."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, *inputs):
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.net(*inputs)
        out = Gaussians3D(*(t.float() for t in out))
        if not all(torch.isfinite(t).all() for t in out):
            print("    fp16 produced non-finite values; rerunning SHARP in fp32")
            out = self.net(*inputs)
        return out


def generate(args) -> dict:
    import rembg

    rb = rembg.new_session("u2net")
    timings = {}

    t = time.time()
    sharp = create_predictor(PredictorParams())
    sharp.load_state_dict(torch.load(args.ckpt, weights_only=True))
    sharp.eval().to(DEV)
    sharp_fp16 = HalfPrecisionSharp(sharp)
    image, _, f0 = io.load_rgb(args.image)
    if args.focal_px:
        f0 = args.focal_px  # known intrinsics override the EXIF-based guess
    h0, w0 = image.shape[:2]
    g0 = predict_image(sharp_fp16, image, f0, DEV)
    mask0 = object_mask(image, rb)
    timings["sharp_input"] = time.time() - t
    Image.fromarray((mask0 * 255).astype(np.uint8)).save(args.out / "mask_input.png")

    # Zero123++ (SHARP parked on CPU to save VRAM)
    t = time.time()
    sharp.to("cpu"); torch.cuda.empty_cache()
    from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

    pipe = DiffusionPipeline.from_pretrained(
        "sudo-ai/zero123plus-v1.2", custom_pipeline="sudo-ai/zero123plus-pipeline", torch_dtype=torch.float16,
        trust_remote_code=True,  # pipeline.py reviewed: diffusers/torch only, no IO or network
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    # Kept fully on the GPU (peak ~5.0 GB fp16). diffusers' model/sequential CPU offload does not work with
    # this custom pipeline (it calls vae.encode directly, bypassing the offload hooks). SHARP sits in RAM meanwhile.
    pipe.to(DEV)
    ys, xs = np.nonzero(mask0)
    side = int(max(np.ptp(ys), np.ptp(xs)) / 0.85)  # object fills ~85% of the square
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    rgba = np.zeros((side, side, 4), np.uint8)
    for yy in range(side):
        sy = cy - side // 2 + yy
        if 0 <= sy < h0:
            x_lo, x_hi = max(0, cx - side // 2), min(w0, cx - side // 2 + side)
            dst = slice(x_lo - (cx - side // 2), x_hi - (cx - side // 2))
            rgba[yy, dst, :3] = image[sy, x_lo:x_hi]
            rgba[yy, dst, 3] = mask0[sy, x_lo:x_hi] * 255
    cond = Image.fromarray(rgba, "RGBA").resize((320, 320), Image.LANCZOS)
    cond.save(args.out / "zp_input.png")
    grid = pipe(cond, num_inference_steps=args.steps, generator=torch.Generator(DEV).manual_seed(args.seed)).images[0]
    grid.save(args.out / "zp_grid.png")
    del pipe; torch.cuda.empty_cache()
    timings["zero123pp"] = time.time() - t
    vw, vh = grid.size[0] // 2, grid.size[1] // 3
    views = [np.asarray(grid.crop(((i % 2) * vw, (i // 2) * vh, (i % 2 + 1) * vw, (i // 2 + 1) * vh)).convert("RGB"))
             for i in range(6)]

    # SHARP on each generated view; keep only the object's front-surface Gaussians
    t = time.time()
    sharp.to(DEV)
    fz = (vw / 2) / math.tan(math.radians(ZP_FOV_DEG / 2))
    view_objs = []
    for v in views:
        gv = predict_image(sharp_fp16, v, fz, DEV)
        view_objs.append(subset(gv, object_front(gv, object_mask(v, rb), fz)))
    timings["sharp_views"] = time.time() - t
    del sharp, sharp_fp16; torch.cuda.empty_cache()

    cache = dict(g0=g0, f0=f0, mask0=mask0, view_objs=view_objs, timings=timings)
    torch.save({k_: (v_.to("cpu") if isinstance(v_, Gaussians3D) else
                     [g.to("cpu") for g in v_] if k_ == "view_objs" else v_) for k_, v_ in cache.items()},
               args.out / "cache.pt")
    return cache


def load_cache(path: Path) -> dict:
    c = torch.load(path, weights_only=False)  # our own file written by generate()
    c["g0"] = Gaussians3D(*c["g0"]).to(DEV)
    c["view_objs"] = [Gaussians3D(*g).to(DEV) for g in c["view_objs"]]
    return c


# ---------------------------------------------------------------- stage 2: align + merge
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--input-elev", type=float, default=None, help="input camera elevation (deg); default: estimated")
    ap.add_argument("--steps", type=int, default=36, help="Zero123++ denoising steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regenerate", action="store_true", help="ignore cache.pt and rerun SHARP + Zero123++")
    ap.add_argument("--focal-px", type=float, default=None, help="input focal length in pixels (default: from EXIF)")
    ap.add_argument("--no-export", action="store_true", help="skip .ply files and preview renders")
    return ap.parse_args(argv)


def run(args) -> dict:
    """Full pipeline; returns the scenes (SHARP only, v1 coarse, v2 final) in the input camera frame."""
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)  # point subsampling in alignment -> reproducible results
    t_all = time.time()

    cache_path = args.out / "cache.pt"
    if cache_path.exists() and not args.regenerate:
        c = load_cache(cache_path)
        print(f"[cache] loaded {cache_path}")
    else:
        c = generate(args)
    g0, f0, mask0, view_objs, timings = c["g0"], c["f0"], c["mask0"], c["view_objs"], dict(c["timings"])
    h0, w0 = mask0.shape
    front0 = object_front(g0, mask0, f0)
    st0 = object_stats(g0.mean_vectors[0, front0])
    sts = [object_stats(g.mean_vectors[0]) for g in view_objs]
    print(f"[1] input: object depth {st0['zf']:.2f} m, height {st0['height'] * 100:.1f} cm")

    # coarse alignment: azimuth sign, center depth factor k and input elevation from the ±30° views
    t = time.time()
    ref0 = sample(g0.mean_vectors[0, front0], 30_000)
    srcs = {i: sample(view_objs[i].mean_vectors[0], 30_000) for i in (0, 5)}
    elevs = [args.input_elev] if args.input_elev is not None else [0.0, 10.0, 20.0, 30.0]
    best = None
    for el0 in elevs:
        for sign in (1, -1):
            for k in np.linspace(0.2, 2.0, 10):
                err = 0.0
                for i in (0, 5):
                    m, _ = initial_transform(sts[i], st0, k, sign * AZIMUTHS[i], ELEVATIONS[i], el0)
                    err += np.median(cKDTree(apply_np(m.cpu().numpy(), srcs[i])).query(ref0)[0])
                if best is None or err < best[0]:
                    best = (err, sign, float(k), el0)
    _, sign, k_near, el0 = best

    # k (object-center depth) is weakly constrained by the near views; pick it by ring closure:
    # how much each generated view overlaps its azimuth neighbours (all 6 views).
    ring_src = [sample(g.mean_vectors[0], 10_000) for g in view_objs]
    tau_ring = 0.05 * float(st0["height"])
    ring_scores = []
    for k in np.linspace(0.3, 1.8, 16):
        pts = [apply_np(initial_transform(sts[i], st0, k, sign * AZIMUTHS[i], ELEVATIONS[i], el0)[0].cpu().numpy(),
                        ring_src[i]) for i in range(6)]
        ov = np.mean([overlap_stats(pts[i], pts[(i + 1) % 6], tau_ring)[1] for i in range(6)])
        ring_scores.append((ov, float(k)))
    ring_ov, k = max(ring_scores)
    print(f"    k from near views {k_near:.2f} -> from ring closure {k:.2f} (neighbour overlap {ring_ov * 100:.1f}%)")
    coarse, c0 = [], None
    for i in range(6):
        m, c0 = initial_transform(sts[i], st0, k, sign * AZIMUTHS[i], ELEVATIONS[i], el0)
        coarse.append(m)
    up = cam_to_obj_rotation(0.0, el0).to(DEV)[1]  # object's (downward) vertical axis in the input frame
    print(f"[2] coarse: azimuth sign {sign:+d}, k {k:.2f}, input elevation {el0:.0f}°")

    height = float(st0["height"])
    metrics = {"coarse": consistency_report(view_objs, coarse, ref0, height, "coarse")}
    refined = joint_refine(view_objs, coarse, ref0, c0, up, height)
    metrics["icp"] = consistency_report(view_objs, refined, ref0, height, "ICP   ")
    for i in range(6):
        corr = compose(refined[i], invert(coarse[i]))
        sc = float(torch.linalg.det(corr[:, :3])) ** (1 / 3)
        rot = corr[:, :3] / sc
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(rot)) - 1) / 2))))
        moved = float((corr[:, :3] @ c0 + corr[:, 3] - c0).norm()) * 1000
        print(f"    view az={sign * AZIMUTHS[i]:+4d}: ICP correction rot {ang:.1f}°, scale {sc:.3f}, "
              f"object-center shift {moved:.1f} mm")
    timings["align"] = time.time() - t

    # merge: v1 (coarse, no partition) vs v2 (ICP + view partition)
    t = time.time()
    v1, n1 = merge(g0, front0, mask0, f0, view_objs, coarse, c0, up, st0["half_w"], partition=False)
    view_objs_cm = match_colors(view_objs, g0.colors[0, front0])
    v2, n2 = merge(g0, front0, mask0, f0, view_objs_cm, refined, c0, up, st0["half_w"], partition=True,
                   dedup_dist=0.03 * height)
    print(f"[3] added gaussians  v1: {sum(n1)} {n1}\n                     v2: {sum(n2)} {n2}")
    torch.save(dict(coarse=[m.cpu() for m in coarse], refined=[m.cpu() for m in refined], c0=c0.cpu(),
                    up=up.cpu(), front0=front0.cpu(), half_w=float(st0["half_w"]), sign=sign, k=k, el0=el0),
               args.out / "align.pt")
    result = dict(g0=g0, v1=v1, v2=v2, c0=c0, f0=f0, front0=front0, mask0=mask0, metrics=metrics)
    if args.no_export:
        return result
    save_ply(g0, f0, (h0, w0), args.out / "sharp_input.ply")
    save_ply(v2, f0, (h0, w0), args.out / "completed.ply")
    timings["merge_save"] = time.time() - t

    # previews: rows = SHARP only / v1 coarse / v2 ICP+partition
    yaws = [-60, -35, 0, 35, 60]
    scenes = [g0, v1, v2]
    rows = [np.concatenate([render(g, f0, w0, h0, yaw, c0).numpy() for yaw in yaws], axis=1) for g in scenes]
    iio.imwrite(args.out / "compare_orbit.png", np.concatenate(rows, axis=0))
    frames = []
    for yaw in list(range(-60, 61, 3)) + list(range(60, -61, -3)):
        frame = np.concatenate([render(g, f0, w0, h0, yaw, c0).numpy() for g in scenes], axis=1)
        frames.append(frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2])  # H.264 needs even dims
    iio.mimwrite(args.out / "compare_orbit.mp4", frames, fps=20, macro_block_size=1)

    timings["total_this_run"] = time.time() - t_all
    print("timings (s):", {k_: round(v_, 1) for k_, v_ in timings.items()})
    print("metrics:", {k_: {kk: round(vv, 2) for kk, vv in v_.items()} for k_, v_ in metrics.items()})
    return result


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
