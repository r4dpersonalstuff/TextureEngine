"""Turunan peta PBR dari height map: normal, ambient occlusion."""
from __future__ import annotations

import numpy as np

from .ops import blur, grad, px


def normal_from_height(h: np.ndarray, depth: float = 0.05, fmt: str = "gl") -> np.ndarray:
    """Height (0..1) -> normal map tangent-space (0..1, float32).

    depth = kedalaman relief sebagai fraksi lebar tile (0.05 = relief 5% dari
    lebar tile; untuk tile 1 m = 5 cm). Hasil identik di semua resolusi.
    fmt: 'gl' (OpenGL/Unity/Blender, Y+) atau 'dx' (DirectX/Unreal, Y-).
    """
    n = h.shape[0]
    dx, dy = grad(h)
    k = depth * n
    nx = -dx * k
    ny = dy * k            # baris naik ke bawah -> Y+ (GL) = +dh/dbaris
    if fmt == "dx":
        ny = -ny
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    out = np.stack([nx * inv, ny * inv, nz * inv], axis=-1) * 0.5 + 0.5
    return out.astype(np.float32)


def ao_from_height(h: np.ndarray, depth: float = 0.05, strength: float = 1.0,
                   radii=(2.0, 6.0, 16.0, 40.0)) -> np.ndarray:
    """Cavity/AO multi-skala dari height. 1 = terbuka, 0 = tertutup rapat."""
    n = h.shape[0]
    occ = np.zeros_like(h)
    wsum = 0.0
    for i, r in enumerate(radii):
        w = 1.0 / (1.0 + 0.35 * i)
        cav = blur(h, r) - h
        # selisih tinggi dibagi radius (dalam satuan tile) ~ tangen sudut oklusi
        a = np.clip(cav * depth * (1024.0 / r) * 0.9 * strength, 0.0, 1.0)
        occ += w * a
        wsum += w
    ao = 1.0 - occ / wsum
    return np.clip(ao, 0.0, 1.0).astype(np.float32)
