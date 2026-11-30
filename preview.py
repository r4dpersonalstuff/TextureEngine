"""Renderer preview PBR sederhana (CPU) untuk thumbnail toko dan pengecekan visual.

Bukan path tracer: GGX specular + diffuse + environment gradien, cukup untuk
menampilkan relief normal, roughness dan metallic seperti di halaman produk.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .engine import Maps

_L = np.array([-0.5, 0.62, 0.62], np.float32)
_L /= np.linalg.norm(_L)


def _env(d: np.ndarray, rough: np.ndarray | float = 0.0) -> np.ndarray:
    """Environment gradien langit/tanah + softbox, diburamkan oleh roughness."""
    y = d[..., 1:2]
    sky = np.array([0.55, 0.68, 0.9], np.float32)
    hor = np.array([0.62, 0.6, 0.56], np.float32)
    gnd = np.array([0.12, 0.10, 0.09], np.float32)
    up = np.clip(y, 0, 1)
    dn = np.clip(-y, 0, 1)
    c = hor * (1 - up) * (1 - dn) + sky * up + gnd * dn
    box = np.clip((d @ _L)[..., None], 0, 1)
    sharp = 1.0 + 60.0 * (1.0 - np.asarray(rough, np.float32)) ** 2
    c = c + np.array([1.0, 0.95, 0.88], np.float32) * (box ** np.asarray(sharp)[..., None] * 3.0 if np.ndim(sharp) else box ** sharp * 3.0)
    return c


def _tonemap(c: np.ndarray) -> np.ndarray:
    c = c * 0.9
    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
    return np.clip(c, 0, 1) ** (1 / 2.2)


def _shade(albedo, rough, metal, ao, N, V, emissive=None, light_scale=3.2):
    """Shading PBR per-piksel. N,V = (...,3) ternormalisasi (ruang dunia)."""
    a_lin = albedo ** 2.2
    f0 = 0.04 * (1 - metal[..., None]) + a_lin * metal[..., None]
    diff = a_lin * (1 - metal[..., None])
    ndl = np.clip((N @ _L)[..., None], 0, 1)
    ndv = np.clip((N * V).sum(-1, keepdims=True), 1e-3, 1)
    Hh = _L + V
    Hh = Hh / np.linalg.norm(Hh, axis=-1, keepdims=True)
    ndh = np.clip((N * Hh).sum(-1, keepdims=True), 0, 1)
    vdh = np.clip((V * Hh).sum(-1, keepdims=True), 0, 1)
    r = rough[..., None]
    a2 = (r * r) ** 2
    D = a2 / (np.pi * (ndh * ndh * (a2 - 1) + 1) ** 2 + 1e-6)
    k = (r + 1) ** 2 / 8
    G = (ndl / (ndl * (1 - k) + k + 1e-6)) * (ndv / (ndv * (1 - k) + k + 1e-6))
    F = f0 + (1 - f0) * (1 - vdh) ** 5
    spec = D * G * F / (4 * ndv * ndl + 1e-4) * ndl
    direct = (diff / np.pi + spec) * light_scale * ndl.clip(0, 1) ** 0 * 1.0
    direct = (diff / np.pi * ndl + spec) * light_scale * np.pi * 0.35
    ao3 = ao[..., None]
    amb = diff * _env(N, 1.0) * 0.55 * ao3
    Rv = 2 * (N * V).sum(-1, keepdims=True) * N - V
    Fe = f0 + (np.maximum(1 - r, f0) - f0) * (1 - ndv) ** 5
    env_s = _env(Rv, rough) * (1 - rough[..., None] ** 2 * 0.6) * 0.8 + _env(N, 1.0) * rough[..., None] ** 2 * 0.3
    refl = Fe * env_s * (ao3 ** 1.5)
    out = direct + amb + refl
    if emissive is not None:
        out = out + (emissive ** 2.2) * 3.0
    return out


def _down(a: np.ndarray, size: int) -> np.ndarray:
    if a.shape[0] <= size:
        return a
    return cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


def render_sphere(m: Maps, size: int = 512, tiles: float = 2.0, ss: int = 2) -> np.ndarray:
    S = size * ss
    tile_px = int(max(96, min(m.size, S / tiles * 1.1)))
    alb, rou, met, ao = (_down(x, tile_px) for x in (m.albedo, m.roughness, m.metallic, m.ao))
    nrm = _down(m.normal_gl * 2 - 1, tile_px)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    emi = None if m.emissive is None else _down(m.emissive, tile_px)

    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    x = (xx + 0.5) / S * 2 - 1
    y = 1 - (yy + 0.5) / S * 2
    r2 = x * x + y * y
    mask = r2 <= 0.985
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    Nw = np.stack([x, y, z], -1)
    lon = np.arctan2(x, z)
    lat = np.arcsin(np.clip(y, -1, 1))
    u = (lon / np.pi + 0.5) * tiles
    v = (0.5 - lat / np.pi) * tiles
    mx = (u * tile_px).astype(np.float32)
    my = (v * tile_px).astype(np.float32)

    def samp(img):
        return cv2.remap(np.ascontiguousarray(img, np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    A, R, Mt, AO, NM = samp(alb), samp(rou), samp(met), samp(ao), samp(nrm)
    E = None if emi is None else samp(emi)
    T = np.stack([z, np.zeros_like(z), -x], -1)
    T = T / np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-4)
    B = np.cross(Nw, T)
    N = NM[..., 0:1] * T + NM[..., 1:2] * B + NM[..., 2:3] * Nw
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    V = np.array([0, 0, 1], np.float32)
    col = _shade(A, R, Mt, AO, N, np.broadcast_to(V, N.shape), E)
    img = _tonemap(col)

    # latar gradien + bayangan lembut
    bgy = np.linspace(0.22, 0.12, S, dtype=np.float32)[:, None, None]
    bg = np.broadcast_to(bgy, (S, S, 3)).copy()
    sh = np.exp(-(((xx / S * 2 - 1 + 0.12) / 0.9) ** 2 + ((yy / S * 2 - 1 - 1.02) / 0.12) ** 2)).astype(np.float32)
    bg *= (1 - 0.6 * sh)[..., None]
    out = np.where(mask[..., None], img, bg)
    # tepi anti-alias lewat downsample
    out = cv2.resize(out.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return out


def render_plane(m: Maps, size: int = 512, tiles: int = 2, ss: int = 1, tilt: float = 0.0) -> np.ndarray:
    """Bidang datar ditiling (tiles x tiles) dengan cahaya miring: memperlihatkan relief & seamless."""
    S = size * ss
    tile_px = S // tiles
    t = int(min(m.size, max(tile_px, 64)))
    alb, rou, met, ao = (_down(x, t) for x in (m.albedo, m.roughness, m.metallic, m.ao))
    nrm = _down(m.normal_gl * 2 - 1, t)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    emi = None if m.emissive is None else _down(m.emissive, t)

    def tile(a):
        return cv2.resize(np.tile(a, (tiles, tiles, 1) if a.ndim == 3 else (tiles, tiles)), (S, S),
                          interpolation=cv2.INTER_AREA if t > tile_px else cv2.INTER_LINEAR)

    A, R, Mt, AO, N = tile(alb), tile(rou), tile(met), tile(ao), tile(nrm)
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    E = None if emi is None else tile(emi)
    V = np.broadcast_to(np.array([0, 0, 1], np.float32), N.shape)
    col = _shade(A, R, Mt, AO, N, V, E, light_scale=3.6)
    return _tonemap(col)


def _label(img: Image.Image, text: str, xy=(8, 6)):
    d = ImageDraw.Draw(img)
    x, y = xy
    d.rectangle([x - 4, y - 3, x + 7 * len(text) + 4, y + 13], fill=(0, 0, 0, 160) if img.mode == "RGBA" else (12, 12, 14))
    d.text((x, y), text, fill=(235, 235, 240))


def _tex_thumb(a: np.ndarray, size: int, is_rgb: bool) -> Image.Image:
    a = _down(a, size) if a.shape[0] > size else a
    if not is_rgb:
        a = np.stack([a] * 3, -1)
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((size, size), Image.LANCZOS)


def contact_sheet(m: Maps, hero: int = 512, thumb: int = 256) -> Image.Image:
    """Lembar preview: sphere + bidang 2x2 + peta-peta (albedo, normal, roughness, AO, height, metallic)."""
    sph = Image.fromarray((render_sphere(m, hero) * 255 + 0.5).astype(np.uint8))
    pln = Image.fromarray((render_plane(m, hero, tiles=2) * 255 + 0.5).astype(np.uint8))
    items = [("albedo", m.albedo, True), ("normal", m.normal_gl, True), ("roughness", m.roughness, False),
             ("ao", m.ao, False), ("height", m.height, False)]
    if m.metallic.max() > 0.01:
        items.append(("metallic", m.metallic, False))
    if m.emissive is not None:
        items.append(("emissive", m.emissive, True))
    cols = 3
    gw = hero * 2
    pad = 10
    rows_thumb = (len(items) + 2) // 3
    W = gw + pad * 3
    # grid peta di bawah: lebar = 2*hero, tiap thumb ~ (gw - 2*pad)/3
    tsz = (gw - pad * 2) // 3
    H = pad + hero + pad + rows_thumb * (tsz + pad) + 34
    sheet = Image.new("RGB", (W, H), (22, 22, 26))
    sheet.paste(sph, (pad, 34))
    sheet.paste(pln, (pad * 2 + hero, 34))
    _label(sheet, f"{m.name}   seed={m.seed}   {m.size}px   seamless", (pad, 10))
    y0 = 34 + hero + pad
    for i, (nm, a, rgb) in enumerate(items):
        r, c = divmod(i, cols)
        t = _tex_thumb(a, tsz, rgb)
        _label(t, nm, (6, 6))
        sheet.paste(t, (pad + c * (tsz + pad), y0 + r * (tsz + pad)))
    return sheet
