"""Minimal z-buffer point-splat preview renderer (no gsplat / CUDA toolkit needed).

Not a real 3DGS rasterizer: each Gaussian is drawn as a 1-3 px opaque disc with a
z-buffer. Good enough to eyeball geometry and holes; use a real 3DGS viewer for quality.
"""
from __future__ import annotations

import math

import torch

from sharp.utils import color_space as cs_utils
from sharp.utils.gaussians import Gaussians3D


def rot_y(deg: float, device) -> torch.Tensor:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], device=device, dtype=torch.float32)


@torch.no_grad()
def render(
    g: Gaussians3D,
    f_px: float,
    width: int,
    height: int,
    yaw_deg: float = 0.0,
    pivot: torch.Tensor | None = None,
    min_opacity: float = 0.3,
    bg: float = 1.0,
    view: torch.Tensor | None = None,
    principal: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Render an sRGB HxWx3 uint8 image, orbiting the scene by `yaw_deg` about `pivot`.

    view: optional 3x4/4x4 world->camera transform applied after the orbit (OpenCV convention).
    principal: optional (cx, cy); default is the image center.
    """
    dev = g.mean_vectors.device
    xyz = g.mean_vectors[0]
    keep = g.opacities[0] > min_opacity
    xyz, rgb, scl = xyz[keep], g.colors[0][keep], g.singular_values[0][keep]
    if yaw_deg:
        p = pivot if pivot is not None else torch.zeros(3, device=dev)
        xyz = (xyz - p) @ rot_y(yaw_deg, dev).T + p
    if view is not None:
        xyz = xyz @ view[:3, :3].T + view[:3, 3]
    cx, cy = principal if principal is not None else (width / 2, height / 2)

    z = xyz[:, 2]
    ok = z > 1e-3
    xyz, rgb, scl, z = xyz[ok], rgb[ok], scl[ok], z[ok]
    u = (f_px * xyz[:, 0] / z + cx).round().long()
    v = (f_px * xyz[:, 1] / z + cy).round().long()
    radius = (f_px * scl.max(dim=1).values / z).clamp(max=1.5).round().long()  # 0 or 1 px

    zbuf = torch.full((height * width,), float("inf"), device=dev)
    entries = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r = max(abs(dx), abs(dy))
            m = radius >= r
            uu, vv = u[m] + dx, v[m] + dy
            inb = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            idx = vv[inb] * width + uu[inb]
            pid = m.nonzero(as_tuple=True)[0][inb]
            entries.append((idx, pid))
    idx = torch.cat([e[0] for e in entries])
    pid = torch.cat([e[1] for e in entries])
    zbuf.scatter_reduce_(0, idx, z[pid], reduce="amin")
    win = z[pid] <= zbuf[idx]

    img = torch.full((height * width, 3), bg, device=dev)
    img[idx[win]] = cs_utils.linearRGB2sRGB(rgb[pid[win]]).clamp(0, 1)
    return (img.view(height, width, 3) * 255).byte().cpu()
