"""Generator noise periodik (tileable): Perlin, fBm, ridged, Worley, domain warp.

Frekuensi selalu bilangan bulat *per tile* sehingga tepi kiri/kanan dan
atas/bawah menyambung sempurna. Karena frekuensi dihitung per-tile (bukan per
piksel), tampilan material sama di semua resolusi; resolusi lebih tinggi hanya
menambah detail halus.
"""
from __future__ import annotations

import cv2
import numpy as np

from .ops import robust_norm, coords


def _quintic(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin(n: int, fx: int, fy: int | None = None, seed: int = 0) -> np.ndarray:
    """Gradient noise periodik, kira-kira -1..1. fx/fy = jumlah sel per tile."""
    fy = fx if fy is None else fy
    fx, fy = max(1, int(fx)), max(1, int(fy))
    rng = np.random.default_rng(seed)
    ang = rng.random((fy, fx)).astype(np.float32) * np.float32(2.0 * np.pi)
    gx, gy = np.cos(ang), np.sin(ang)

    tx = np.arange(n, dtype=np.float32) * np.float32(fx / n)
    ty = np.arange(n, dtype=np.float32) * np.float32(fy / n)
    fxl, fyl = np.floor(tx), np.floor(ty)
    ux, uy = tx - fxl, ty - fyl
    ix0, iy0 = fxl.astype(np.int64), fyl.astype(np.int64)
    ix1, iy1 = (ix0 + 1) % fx, (iy0 + 1) % fy
    ix0, iy0 = ix0 % fx, iy0 % fy
    sx, sy = _quintic(ux)[None, :], _quintic(uy)[:, None]
    ux, uy = ux[None, :], uy[:, None]

    def corner(ix, iy, dx, dy):
        idx = np.ix_(iy, ix)
        return gx[idx] * dx + gy[idx] * dy

    n00 = corner(ix0, iy0, ux, uy)
    n10 = corner(ix1, iy0, ux - 1.0, uy)
    n01 = corner(ix0, iy1, ux, uy - 1.0)
    n11 = corner(ix1, iy1, ux - 1.0, uy - 1.0)
    a = n00 + (n10 - n00) * sx
    b = n01 + (n11 - n01) * sx
    return ((a + (b - a) * sy) * 1.41).astype(np.float32)


def fbm(n: int, fx: int, fy: int | None = None, octaves: int = 6, gain: float = 0.5,
        lacunarity: int = 2, seed: int = 0, ridged: bool = False,
        turbulence: bool = False) -> np.ndarray:
    """Fractal noise 0..1 (dinormalisasi robust). fx/fy berbeda -> noise anisotropik."""
    fy = fx if fy is None else fy
    total = np.zeros((n, n), np.float32)
    amp, wsum = 1.0, 0.0
    for o in range(octaves):
        cfx, cfy = int(fx * lacunarity ** o), int(fy * lacunarity ** o)
        if o > 0 and max(cfx, cfy) > n // 2:
            break
        cfx, cfy = min(cfx, n // 2), min(cfy, n // 2)
        v = perlin(n, cfx, cfy, seed + o * 101)
        if ridged:
            v = 1.0 - np.abs(v)
            v = v * v
        elif turbulence:
            v = np.abs(v)
        total += np.float32(amp) * v
        wsum += amp
        amp *= gain
    return robust_norm(total / max(wsum, 1e-6))


def worley(n: int, freq: int, seed: int = 0, jitter: float = 1.0,
           metric: str = "euclid") -> dict:
    """Voronoi/Worley periodik. Jarak dalam satuan sel (1 = lebar sel).

    Mengembalikan F1, F2, id (acak per sel 0..1), dx, dy (vektor ke titik terdekat).
    """
    rng = np.random.default_rng(seed)
    pts = (0.5 + (rng.random((freq, freq, 2)) - 0.5) * jitter).astype(np.float32)
    cid = rng.random((freq, freq)).astype(np.float32)

    t = np.arange(n, dtype=np.float32) * np.float32(freq / n)
    tf = np.floor(t)
    u = t - tf
    ci = tf.astype(np.int64)
    X, Y = u[None, :], u[:, None]

    f1 = np.full((n, n), 9.0, np.float32)
    f2 = np.full((n, n), 9.0, np.float32)
    oid = np.zeros((n, n), np.float32)
    ox = np.zeros((n, n), np.float32)
    oy = np.zeros((n, n), np.float32)
    for oyi in (-1, 0, 1):
        iy = (ci + oyi) % freq
        for oxi in (-1, 0, 1):
            ix = (ci + oxi) % freq
            idx = np.ix_(iy, ix)
            ddx = pts[..., 0][idx] + oxi - X
            ddy = pts[..., 1][idx] + oyi - Y
            if metric == "manhattan":
                d = np.abs(ddx) + np.abs(ddy)
            elif metric == "chebyshev":
                d = np.maximum(np.abs(ddx), np.abs(ddy))
            else:
                d = np.sqrt(ddx * ddx + ddy * ddy)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            oid = np.where(closer, cid[idx], oid)
            ox = np.where(closer, ddx, ox)
            oy = np.where(closer, ddy, oy)
            f1 = np.where(closer, d, f1)
    return dict(F1=f1, F2=f2, id=oid, dx=ox, dy=oy)


def warp_with(img: np.ndarray, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    """Warp gambar periodik; wx/wy = pergeseran dalam piksel."""
    n = img.shape[0]
    xs = np.arange(n, dtype=np.float32)
    mapx = (xs[None, :] + wx).astype(np.float32)
    mapy = (xs[:, None] + wy).astype(np.float32)
    return cv2.remap(np.ascontiguousarray(img, dtype=np.float32), mapx, mapy,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def warp(img: np.ndarray, amount: float = 0.03, freq: int = 4, seed: int = 0,
         octaves: int = 3) -> np.ndarray:
    """Domain warp: geser gambar memakai noise. amount = pergeseran maks (fraksi tile)."""
    n = img.shape[0]
    wx = (fbm(n, freq, octaves=octaves, seed=seed) - 0.5) * 2.0 * amount * n
    wy = (fbm(n, freq, octaves=octaves, seed=seed + 7) - 0.5) * 2.0 * amount * n
    return warp_with(img, wx, wy)


def fine_grain(n: int, seed: int = 0, freq: int | None = None) -> np.ndarray:
    """Noise butiran halus (0..1) untuk variasi mikro."""
    f = freq or max(8, n // 8)
    return fbm(n, f, octaves=2, gain=0.6, seed=seed)


def vgrad(n: int):
    """Gradient 0..1 arah baris (kolom vektor)."""
    return coords(n)[1]
