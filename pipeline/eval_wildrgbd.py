"""Evaluate SHARP-only vs side-completed Gaussians on WildRGB-D cup (val split, no hand scenes).

Per scene: input = frame 0; targets = frames whose viewing direction around the object differs
from the input by ~15..180 deg (from GT camera-to-world poses). Both methods are scaled to GT
metric depth with the same factor, rendered with the same point renderer at the GT target pose,
and scored inside the target's object mask (PSNR / SSIM / LPIPS / DISTS + coverage).

Usage: python eval_wildrgbd.py CKPT OUT_DIR [--scenes N]
"""
from __future__ import annotations

import argparse
import io as pyio
import json
import time
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import piq
import torch
from PIL import Image
from scipy import ndimage

from complete_object import DEV, parse_args, run
from remote_zip import RemoteSplitZip
from sharp.utils.gaussians import apply_transform
from splat_preview import render

TARGET_ANGLES = [15, 30, 45, 60, 90, 120, 180]
ANGLE_TOL = 7.5
PARTS = ["cup.z01", "cup.z02", "cup.z03", "cup.zip"]


# ---------------------------------------------------------------- data
def load_scene(z: RemoteSplitZip, scene: str, cache: Path) -> dict:
    """Fetch metadata, poses and the frames we need; picks targets by viewing angle."""
    root = f"cup/{scene}"
    meta = json.loads(z.read(f"{root}/metadata"))
    k = np.array(meta["K"]).reshape(3, 3).T  # stored column-major
    poses = {}
    for line in z.read(f"{root}/cam_poses.txt").decode().splitlines():
        vals = line.split()
        if len(vals) == 17:
            poses[int(vals[0])] = np.array(vals[1:], float).reshape(4, 4)  # camera-to-world, OpenCV

    def frame(kind: str, fid: int) -> np.ndarray:
        path = cache / scene / kind / f"{fid:05d}.png"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(f"{root}/{kind}/{fid:05d}.png"))
        return np.asarray(Image.open(path))

    fid0 = min(poses)
    depth0 = frame("depth", fid0).astype(np.float32) / 1000.0  # meters
    mask0 = frame("masks", fid0) > 127
    ys, xs = np.nonzero(mask0 & (depth0 > 0))
    zc = depth0[ys, xs]
    pts_cam = np.stack([(xs - k[0, 2]) * zc / k[0, 0], (ys - k[1, 2]) * zc / k[1, 1], zc], 1)
    center = np.median(pts_cam @ poses[fid0][:3, :3].T + poses[fid0][:3, 3], axis=0)  # object center, world

    def view_dir(fid):
        d = poses[fid][:3, 3] - center
        return d / np.linalg.norm(d)

    d0 = view_dir(fid0)
    angles = {fid: float(np.degrees(np.arccos(np.clip(view_dir(fid) @ d0, -1, 1)))) for fid in poses}
    targets = []
    for a in TARGET_ANGLES:
        fid, ang = min(angles.items(), key=lambda kv: abs(kv[1] - a))
        if abs(ang - a) <= ANGLE_TOL:
            targets.append(dict(target_angle=a, angle=ang, fid=fid))

    input_png = cache / scene / "rgb" / f"{fid0:05d}.png"
    frame("rgb", fid0)
    for t in targets:
        t["rgb"], t["mask"] = frame("rgb", t["fid"]), frame("masks", t["fid"]) > 127
        t["rel"] = np.linalg.inv(poses[t["fid"]]) @ poses[fid0]  # input cam -> target cam
    return dict(k=k, input_png=input_png, depth0=depth0, mask0=mask0, targets=targets)


# ---------------------------------------------------------------- metrics
METRIC_DEV = torch.device("cpu")  # crops are small; keeps the VGG nets out of VRAM
LPIPS = piq.LPIPS(reduction="none").to(METRIC_DEV)
DISTS = piq.DISTS(reduction="none").to(METRIC_DEV)


def score(pred: np.ndarray, covered: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    """Metrics inside the (slightly dilated) GT object mask; everything else set to white."""
    m = ndimage.binary_dilation(mask, iterations=3)
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, ys.min() - 8), min(m.shape[0], ys.max() + 9)
    x0, x1 = max(0, xs.min() - 8), min(m.shape[1], xs.max() + 9)

    def prep(img):
        t = torch.from_numpy(img[y0:y1, x0:x1].copy()).float().div(255).permute(2, 0, 1)[None].to(METRIC_DEV)
        mm = torch.from_numpy(m[y0:y1, x0:x1]).to(METRIC_DEV)
        return torch.where(mm, t, torch.ones_like(t))

    p, g = prep(pred), prep(gt)
    if min(p.shape[-2:]) < 162:  # DISTS/LPIPS need a minimum size; upsample small crops
        sc = 162 / min(p.shape[-2:])
        p = torch.nn.functional.interpolate(p, scale_factor=sc, mode="bilinear")
        g = torch.nn.functional.interpolate(g, scale_factor=sc, mode="bilinear")
    mse = ((p - g) ** 2).mean().item()
    return dict(
        psnr=10 * np.log10(1 / max(mse, 1e-10)),
        ssim=piq.ssim(p.clamp(0, 1), g.clamp(0, 1), data_range=1.0).item(),
        lpips=LPIPS(p, g).item(),
        dists=DISTS(p, g).item(),
        coverage=float(covered[mask].mean()),
    )


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--scenes", type=int, default=10, help="max number of val scenes")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(__file__).resolve().parent.parent / "data" / "wildrgbd"
    z = RemoteSplitZip(PARTS, data_dir)
    nvs = json.loads(z.read("cup/nvs_list.json"))
    types = json.loads(z.read("cup/types.json"))
    hand = set(types.get("hand", []))
    scenes = [s for s in nvs["val"] if s not in hand][: args.scenes]
    print(f"val scenes (no hand): {scenes}", flush=True)

    results_path = args.out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for scene in scenes:
        if scene in results:
            continue
        t0 = time.time()
        sd = load_scene(z, scene, data_dir / "cup")
        if not sd["targets"]:
            print(f"{scene}: no target frames in range, skipped", flush=True)
            continue
        k = sd["k"]
        h, w = sd["depth0"].shape
        res = run(parse_args([str(sd["input_png"]), str(args.ckpt), str(args.out / scene.replace("/", "_")),
                              "--focal-px", str(k[0, 0]), "--no-export"]))

        # metric scale: GT depth vs SHARP depth of the object's visible surface (same for both methods)
        z_sharp = res["g0"].mean_vectors[0, res["front0"], 2].median().item()
        gt_d = sd["depth0"][sd["mask0"] & (sd["depth0"] > 0)]
        scale = float(np.median(gt_d)) / z_sharp
        s_mat = torch.cat([torch.eye(3, device=DEV) * scale, torch.zeros(3, 1, device=DEV)], dim=1)
        methods = {"sharp": apply_transform(res["g0"], s_mat), "completed": apply_transform(res["v2"], s_mat)}

        rows, per_target = [], []
        for t in sd["targets"]:
            view = torch.from_numpy(t["rel"]).float().to(DEV)
            row, rec = [t["rgb"]], dict(target_angle=t["target_angle"], angle=t["angle"], fid=t["fid"])
            for name, g in methods.items():
                kw = dict(view=view, principal=(k[0, 2], k[1, 2]))
                white = render(g, k[0, 0], w, h, bg=1.0, **kw).numpy()
                black = render(g, k[0, 0], w, h, bg=0.0, **kw).numpy()
                covered = (white == black).all(axis=2)
                rec[name] = score(white, covered, t["rgb"], t["mask"])
                row.append(white)
            per_target.append(rec)
            rows.append(np.concatenate(row, axis=0))  # GT / SHARP / completed stacked vertically
        iio.imwrite(args.out / f"{scene.replace('/', '_')}_views.jpg", np.concatenate(rows, axis=1), quality=85)
        results[scene] = dict(scale=scale, targets=per_target, seconds=time.time() - t0)
        results_path.write_text(json.dumps(results, indent=1))
        print(f"{scene}: scale {scale:.3f}, {len(per_target)} targets, {time.time() - t0:.0f}s", flush=True)
        for r in per_target:
            print(f"   {r['angle']:6.1f}°  LPIPS {r['sharp']['lpips']:.3f} -> {r['completed']['lpips']:.3f}   "
                  f"DISTS {r['sharp']['dists']:.3f} -> {r['completed']['dists']:.3f}   "
                  f"cov {r['sharp']['coverage']:.2f} -> {r['completed']['coverage']:.2f}", flush=True)
        del res, methods
        torch.cuda.empty_cache()

    summarize(results, args.out)


def summarize(results: dict, out: Path):
    lines = ["| target angle | n | method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | coverage ↑ |", "|---|---|---|---|---|---|---|---|"]
    for a in TARGET_ANGLES:
        recs = [r for s in results.values() for r in s["targets"] if r["target_angle"] == a]
        if not recs:
            continue
        for name in ("sharp", "completed"):
            mean = {m: np.mean([r[name][m] for r in recs]) for m in ("psnr", "ssim", "lpips", "dists", "coverage")}
            lines.append(f"| {a}° | {len(recs)} | {name} | {mean['psnr']:.2f} | {mean['ssim']:.3f} | "
                         f"{mean['lpips']:.3f} | {mean['dists']:.3f} | {mean['coverage']:.2f} |")
    table = "\n".join(lines)
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
