"""Pola struktural tileable: bata, hexagon, panel sci-fi, pelat diamond, anyaman."""
from __future__ import annotations

import numpy as np

from .ops import smoothstep


def brick_grid(n: int, cols: int, rows: int, seed: int = 0, stagger: float = 0.5) -> dict:
    """Susunan bata. rows harus genap bila stagger != 0 agar menyambung.

    d  = jarak ke tepi bata terdekat (satuan UV)
    id = nilai acak 0..1 per bata
    """
    if stagger and rows % 2:
        rows += 1
    xs = np.arange(n, dtype=np.float32) * np.float32(cols / n)
    ys = np.arange(n, dtype=np.float32) * np.float32(rows / n)
    row = np.floor(ys).astype(np.int64)
    fv = ys - row
    off = (row % 2).astype(np.float32) * np.float32(stagger)
    xo = xs[None, :] - off[:, None]
    cf = np.floor(xo)
    fu = xo - cf
    colid = cf.astype(np.int64) % cols
    rng = np.random.default_rng(seed)
    table = rng.random((rows, cols)).astype(np.float32)
    rid = table[row[:, None], colid]
    du = np.minimum(fu, 1.0 - fu) / cols
    dv = (np.minimum(fv, 1.0 - fv) / rows)[:, None]
    d = np.minimum(du, dv)
    return dict(d=d.astype(np.float32), id=rid, fu=fu, fv=np.broadcast_to(fv[:, None], (n, n)),
                rows=rows, cols=cols)


def hex_grid(n: int, cols: int, seed: int = 0) -> dict:
    """Grid hexagon seamless. cols=14 / 26 memberi hex hampir sempurna pada tile persegi."""
    rows = max(1, int(round(cols / np.sqrt(3.0))))
    s = np.sqrt(3.0, dtype=np.float64)
    x = (np.arange(n, dtype=np.float32) * np.float32(cols / n))[None, :]
    y = (np.arange(n, dtype=np.float32) * np.float32(rows * s / n))[:, None]
    ax = x % 1.0 - 0.5
    ay = y % s - s / 2
    bx = (x + 0.5) % 1.0 - 0.5
    by = (y + s / 2) % s - s / 2
    use_a = (ax * ax + ay * ay) < (bx * bx + by * by)
    pxl = np.where(use_a, ax, bx).astype(np.float32)
    pyl = np.where(use_a, ay, by).astype(np.float32)
    ix = np.where(use_a, np.floor(x), np.floor(x + 0.5)).astype(np.int64) % cols
    iy = np.where(use_a, np.floor(y / s), np.floor((y + s / 2) / s)).astype(np.int64) % rows
    lat = (~use_a).astype(np.int64)
    rng = np.random.default_rng(seed)
    table = rng.random((2, rows, cols)).astype(np.float32)
    rid = table[lat, iy, ix]
    k = np.float32(0.8660254)
    edge = np.maximum.reduce([np.abs(pxl), np.abs(pxl * 0.5 + pyl * k), np.abs(-pxl * 0.5 + pyl * k)])
    d = (0.5 - edge) / cols            # jarak ke tepi hex dalam UV
    r = np.sqrt(pxl * pxl + pyl * pyl)
    return dict(d=d.astype(np.float32), id=rid, r=r.astype(np.float32), cols=cols, rows=rows)


def panel_layout(n: int, g: int, seed: int = 0, sizes=None, weights=None) -> dict:
    """Panel persegi panjang berukuran acak pada grid g x g (seamless).

    Mengembalikan jarak ke tepi panel (satuan UV), koordinat lokal panel (satuan sel)
    dan atribut acak per panel.
    """
    sizes = sizes or [(1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (3, 2), (2, 3), (4, 2), (4, 4)]
    weights = np.array(weights or [3, 3, 3, 3, 1.5, 1.5, 1.5, 1, 0.5], dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    occ = np.zeros((g, g), bool)
    ox = np.zeros((g, g), np.float32)
    oy = np.zeros((g, g), np.float32)
    pw = np.ones((g, g), np.float32)
    ph = np.ones((g, g), np.float32)
    pid = np.zeros((g, g), np.int64)
    k = 0
    for idx in rng.permutation(g * g):
        cy, cx = divmod(int(idx), g)
        if occ[cy, cx]:
            continue
        w = h = 1
        for _ in range(8):
            cw, ch = sizes[int(rng.choice(len(sizes), p=weights))]
            if cw > g or ch > g:
                continue
            if all(not occ[(cy + j) % g, (cx + i) % g] for j in range(ch) for i in range(cw)):
                w, h = cw, ch
                break
        for j in range(h):
            for i in range(w):
                yy, xx = (cy + j) % g, (cx + i) % g
                occ[yy, xx] = True
                ox[yy, xx], oy[yy, xx] = i, j
                pw[yy, xx], ph[yy, xx] = w, h
                pid[yy, xx] = k
        k += 1
    attrs = rng.random((k + 1, 6)).astype(np.float32)

    t = np.arange(n, dtype=np.float32) * np.float32(g / n)
    tf = np.floor(t)
    u = t - tf
    ci = tf.astype(np.int64)
    idx = np.ix_(ci, ci)
    fu, fv = u[None, :], u[:, None]
    lx = ox[idx] + fu
    ly = oy[idx] + fv
    w_, h_ = pw[idx], ph[idx]
    d = np.minimum(np.minimum(lx, w_ - lx), np.minimum(ly, h_ - ly))
    return dict(d=(d / g).astype(np.float32), lx=lx, ly=ly, w=w_, h=h_,
                id=pid[idx], attr=attrs[pid[idx]], g=g)


def diamond_plate(n: int, cells: int = 10, half_len: float = 0.40, half_w: float = 0.09) -> np.ndarray:
    """Height 0..1 pelat tapak diamond (batang bersilang 90 derajat). cells harus genap."""
    cells += cells % 2
    xs = np.arange(n, dtype=np.float32) * np.float32(cells / n)
    ix = np.floor(xs)
    f = xs - ix - 0.5
    parity = ((ix[None, :] + ix[:, None]) % 2) == 0
    fx, fy = f[None, :], f[:, None]
    p0, q0 = (fx + fy) * 0.7071, (fx - fy) * 0.7071
    along = np.where(parity, p0, q0)
    across = np.where(parity, q0, p0)
    dxs = np.maximum(np.abs(along) - half_len, 0.0)
    dist = np.sqrt(dxs * dxs + across * across)
    prof = np.sqrt(np.clip(1.0 - (dist / half_w) ** 2, 0.0, 1.0))
    return prof.astype(np.float32)


def weave(n: int, threads: int = 40) -> dict:
    """Anyaman plain-weave. Mengembalikan height, id benang vertikal/horizontal."""
    xs = np.arange(n, dtype=np.float32) * np.float32(threads / n)
    ix = np.floor(xs)
    f = xs - ix
    over = ((ix[None, :] + ix[:, None]) % 2) == 0
    fx, fy = f[None, :], f[:, None]
    warp_h = np.sin(np.pi * fx) ** 0.6
    weft_h = np.sin(np.pi * fy) ** 0.6
    h_over = warp_h * (0.72 + 0.28 * np.sin(np.pi * fy))
    h_under = weft_h * (0.72 + 0.28 * np.sin(np.pi * fx))
    h = np.where(over, h_over, h_under).astype(np.float32)
    return dict(h=h, over=over, col=np.broadcast_to(ix[None, :], (n, n)).astype(np.int64),
                row=np.broadcast_to(ix[:, None], (n, n)).astype(np.int64))


def bevel(d: np.ndarray, gap: float, width: float) -> np.ndarray:
    """Profil bevel dari jarak-ke-tepi: 0 di celah, 1 di permukaan datar."""
    return smoothstep(d, gap, gap + width)
