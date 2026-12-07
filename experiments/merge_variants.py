"""Compare merge variants on the cached WildRGB-D cup scenes (no regeneration, no ICP rerun).

Needs a finished `eval_wildrgbd.py` run in REPO/outputs/eval_wildrgbd_cup (cache.pt + align.pt per scene).
Usage: python experiments/merge_variants.py REPO_ROOT
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "pipeline"))

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from complete_object import (DEV, concat, front_depth_map, load_cache, lookup, match_colors, object_front,
                             object_stats, subset)
from eval_wildrgbd import PARTS, load_scene, score
from remote_zip import RemoteSplitZip
from sharp.utils.gaussians import apply_transform
from splat_preview import render

OUT = ROOT / "outputs" / "eval_wildrgbd_cup"


def merge_v(g0, front0, mask0, f0, view_objs, transforms, c0, up, half_w, height, cone_deg=0.0, near=0.0):
    h0, w0 = mask0.shape
    m0 = torch.from_numpy(ndimage.binary_erosion(mask0, iterations=2)).to(DEV)
    zb, grid_ = front_depth_map(g0.mean_vectors[0, front0], f0, w0, h0)
    margin = 0.05 * half_w

    def horiz_dir(x):
        d = x - c0
        d = d - (d @ up)[..., None] * up
        return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    cam_dirs = torch.stack([horiz_dir(m[:, 3]) for m in transforms])
    in_dir = horiz_dir(torch.zeros(3, device=DEV))
    tree = cKDTree(g0.mean_vectors[0, front0].cpu().numpy()) if near > 0 else None
    added = []
    for i, (g, m) in enumerate(zip(view_objs, transforms)):
        go = apply_transform(g, m)
        xyz = go.mean_vectors[0]
        zf, u, v, inb = lookup(zb, grid_, xyz, f0, w0, h0)
        keep = inb & m0[v, u] & (xyz[:, 2] > zf + margin)
        hd = horiz_dir(xyz)
        keep &= (hd @ cam_dirs.T).argmax(dim=1) == i
        if cone_deg > 0:
            keep &= (hd @ in_dir) < math.cos(math.radians(cone_deg))
        if tree is not None:
            d, _ = tree.query(xyz.cpu().numpy(), distance_upper_bound=near * height)
            keep &= torch.from_numpy(~np.isfinite(d)).to(DEV)
        added.append(subset(go, keep))
    return concat([g0] + added)


VARIANTS = {
    "base": {},
    "cone30": dict(cone_deg=30), "cone45": dict(cone_deg=45), "cone60": dict(cone_deg=60),
    "near3": dict(near=0.03), "near6": dict(near=0.06),
    "cone45_near3": dict(cone_deg=45, near=0.03),
}

z = RemoteSplitZip(PARTS, ROOT / "data" / "wildrgbd")
res_all = json.loads((OUT / "results.json").read_text())
rows = []
for scene in res_all:
    d = OUT / scene.replace("/", "_")
    sd = load_scene(z, scene, ROOT / "data" / "wildrgbd" / "cup")
    c = load_cache(d / "cache.pt")
    a = torch.load(d / "align.pt", weights_only=False)
    g0, f0, mask0, vobjs = c["g0"], c["f0"], c["mask0"], c["view_objs"]
    front0 = a["front0"].to(DEV)
    st0 = object_stats(g0.mean_vectors[0, front0])
    vcm = match_colors(vobjs, g0.colors[0, front0])
    refined = [m.to(DEV) for m in a["refined"]]
    c0, up = a["c0"].to(DEV), a["up"].to(DEV)
    scale = res_all[scene]["scale"]
    s_mat = torch.cat([torch.eye(3, device=DEV) * scale, torch.zeros(3, 1, device=DEV)], dim=1)
    k = sd["k"]
    h, w = sd["depth0"].shape
    for name, kw in VARIANTS.items():
        g = merge_v(g0, front0, mask0, f0, vcm, refined, c0, up, a["half_w"], float(st0["height"]), **kw)
        g = apply_transform(g, s_mat)
        for t in sd["targets"]:
            view = torch.from_numpy(t["rel"]).float().to(DEV)
            kw2 = dict(view=view, principal=(k[0, 2], k[1, 2]))
            white = render(g, k[0, 0], w, h, bg=1.0, **kw2).numpy()
            black = render(g, k[0, 0], w, h, bg=0.0, **kw2).numpy()
            r = score(white, (white == black).all(axis=2), t["rgb"], t["mask"])
            rows.append(dict(scene=scene, variant=name, angle=t["target_angle"], **r))
    print(scene, "done", flush=True)

(OUT / "merge_variants.json").write_text(json.dumps(rows))
angles = sorted({r["angle"] for r in rows})
print("variant      " + " ".join(f"{a:>13}" for a in angles) + "   (LPIPS / DISTS)")
for name in VARIANTS:
    cells = []
    for a in angles:
        rs = [r for r in rows if r["variant"] == name and r["angle"] == a]
        cells.append(f"{np.mean([r['lpips'] for r in rs]):.3f}/{np.mean([r['dists'] for r in rs]):.3f}")
    print(f"{name:12s} " + " ".join(f"{c:>13}" for c in cells))
