"""Operator dasar untuk TextureEngine.

Semua operator memperlakukan gambar sebagai *periodik* (tileable): blur memakai
FFT (otomatis wrap), turunan memakai np.roll. Dengan begitu hasil akhir selalu
seamless tanpa perlu langkah "make seamless" di akhir.

Konvensi:
  * gambar float32, nilai 0..1, bentuk (N, N) atau (N, N, 3)
  * ukuran piksel pada parameter (mis. sigma blur) dinyatakan pada resolusi
    referensi 1024 px dan otomatis diskalakan, jadi tampilan sama di 512/2048/4096.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

REF = 1024.0


def px(n: int, v: float) -> float:
    """Skala nilai piksel (pada referensi 1024) ke resolusi n."""
    return v * n / REF


# --------------------------------------------------------------------------- range
def robust_norm(a: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """Normalisasi ke 0..1 memakai persentil (tahan terhadap outlier)."""
    sub = a[::4, ::4]
    l, h = np.percentile(sub, [lo, hi])
    if h - l < 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - l) / (h - l), 0.0, 1.0).astype(np.float32)


def norm(a: np.ndarray) -> np.ndarray:
    """Normalisasi min-max ke 0..1."""
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def remap(a, lo, hi):
    return np.clip((a - lo) / (hi - lo + 1e-9), 0.0, 1.0).astype(np.float32)


def smoothstep(a, e0, e1):
    t = np.clip((a - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def contrast(a, k, pivot=0.5):
    return np.clip((a - pivot) * k + pivot, 0.0, 1.0).astype(np.float32)


def gamma(a, g):
    return np.power(np.clip(a, 0.0, 1.0), g).astype(np.float32)


def lerp(a, b, t):
    t = np.asarray(t, dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if t.ndim == 2 and (a.ndim == 3 or b.ndim == 3):
        t = t[..., None]
    return (a + (b - a) * t).astype(np.float32)


# --------------------------------------------------------------------------- color
def hex_rgb(s: str) -> np.ndarray:
    s = s.lstrip("#")
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def ramp(t: np.ndarray, stops) -> np.ndarray:
    """Gradient map: t (0..1) -> RGB. stops = [(pos, '#rrggbb'), ...]."""
    pos = np.array([p for p, _ in stops], dtype=np.float32)
    cols = np.stack([hex_rgb(c) if isinstance(c, str) else np.asarray(c, np.float32)
                     for _, c in stops])
    flat = np.clip(t, 0.0, 1.0).ravel()
    out = np.empty(t.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(flat, pos, cols[:, c]).reshape(t.shape)
    return out


def tint(rgb: np.ndarray, color, amount) -> np.ndarray:
    """Kalikan warna dengan 'color' (hex/array) sebesar 'amount' (skalar atau peta)."""
    c = hex_rgb(color) if isinstance(color, str) else np.asarray(color, np.float32)
    return lerp(rgb, rgb * c, amount)


# --------------------------------------------------------------------------- filtering
_kernel_cache: dict = {}


def _gauss_kernel(n: int, sigma: float) -> np.ndarray:
    key = (n, round(float(sigma), 4))
    k = _kernel_cache.get(key)
    if k is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        k = np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2)).astype(np.float32)
        if len(_kernel_cache) > 24:
            _kernel_cache.clear()
        _kernel_cache[key] = k
    return k


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur periodik via FFT. sigma pada referensi 1024 px."""
    if a.ndim == 3:
        return np.stack([blur(a[..., c], sigma) for c in range(a.shape[2])], axis=-1)
    n = a.shape[0]
    s = px(n, sigma)
    if s < 0.05:
        return a
    f = sfft.rfft2(a, workers=2)
    return sfft.irfft2(f * _gauss_kernel(n, s), s=a.shape, workers=2).astype(np.float32)


def grad(h: np.ndarray):
    """Turunan central-difference periodik, per piksel. Mengembalikan (d/dx, d/dy_baris)."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
    return dx, dy


def curvature(h: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """>0 di punggungan/tepi cembung, <0 di cekungan. Dinormalisasi ke kira-kira -1..1."""
    c = h - blur(h, sigma)
    s = np.percentile(np.abs(c[::4, ::4]), 98) + 1e-8
    return np.clip(c / s, -1.0, 1.0).astype(np.float32)


def coords(n: int):
    """Koordinat UV 0..1 (kolom, baris) siap broadcast."""
    u = np.arange(n, dtype=np.float32) / np.float32(n)
    return u[None, :], u[:, None]
