"""Ekspor set peta PBR ke PNG, plus packed map untuk Unity/Unreal/glTF."""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from .engine import Maps

PACKS = ("orm", "unity_hdrp", "unity_urp")


def _u8(a):
    return (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def _save(arr, path, mode=None):
    Image.fromarray(arr, mode).save(path, optimize=False)


def save_maps(m: Maps, outdir: str, name: str | None = None, normal_format: str = "gl",
              packs=("orm",), separate: bool = True, height16: bool = True) -> list[str]:
    """Simpan semua peta. Mengembalikan daftar path file.

    normal_format : 'gl' (Unity, Blender, Godot) atau 'dx' (Unreal)
    packs         : 'orm' (R=AO G=Rough B=Metal; Unreal/glTF),
                    'unity_hdrp' (MaskMap: R=Metal G=AO B=0 A=Smoothness),
                    'unity_urp'  (RGB=Metal A=Smoothness)
    """
    name = name or m.name
    os.makedirs(outdir, exist_ok=True)
    files = []

    def p(suffix):
        f = os.path.join(outdir, f"{name}_{suffix}.png")
        files.append(f)
        return f

    _save(_u8(m.albedo), p("albedo"))
    _save(_u8(m.normal(normal_format)), p(f"normal_{normal_format}"))
    if separate:
        _save(_u8(m.roughness), p("roughness"))
        _save(_u8(m.ao), p("ao"))
        if m.metallic.max() > 0.01:
            _save(_u8(m.metallic), p("metallic"))
    h = np.clip(m.height, 0, 1)
    if height16:
        _save((h * 65535.0 + 0.5).astype(np.uint16), p("height"))
    else:
        _save(_u8(h), p("height"))
    if m.emissive is not None:
        _save(_u8(m.emissive), p("emissive"))

    smooth = 1.0 - m.roughness
    zero = np.zeros_like(m.ao)
    for pk in packs:
        if pk == "orm":
            _save(_u8(np.stack([m.ao, m.roughness, m.metallic], -1)), p("orm"))
        elif pk == "unity_hdrp":
            _save(_u8(np.stack([m.metallic, m.ao, zero, smooth], -1)), p("maskmap"))
        elif pk == "unity_urp":
            _save(_u8(np.stack([m.metallic, m.metallic, m.metallic, smooth], -1)), p("metallic_smoothness"))
        else:
            raise ValueError(f"pack tidak dikenal: {pk} (pilihan: {', '.join(PACKS)})")

    meta = dict(material=m.name, seed=m.seed, size=m.size, relief_depth=m.depth,
                normal_format=normal_format, tileable=True, params=m.params,
                note="relief_depth = kedalaman relief sebagai fraksi lebar tile (untuk skala displacement/parallax)")
    mf = os.path.join(outdir, f"{name}_info.json")
    with open(mf, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    files.append(mf)
    return files
