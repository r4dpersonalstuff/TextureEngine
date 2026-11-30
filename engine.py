"""TextureEngine: orkestrasi resep -> set peta PBR lengkap."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import registry
from .maps import ao_from_height, normal_from_height
from .ops import norm


@dataclass
class Maps:
    """Set peta PBR. albedo/normal/emissive = (N,N,3); lainnya (N,N). Semua float32 0..1."""
    name: str
    seed: int
    size: int
    depth: float
    albedo: np.ndarray
    height: np.ndarray
    roughness: np.ndarray
    metallic: np.ndarray
    ao: np.ndarray
    normal_gl: np.ndarray
    emissive: np.ndarray | None = None
    params: dict = field(default_factory=dict)

    def normal(self, fmt: str = "gl") -> np.ndarray:
        if fmt == "gl":
            return self.normal_gl
        n = self.normal_gl.copy()
        n[..., 1] = 1.0 - n[..., 1]       # flip Y -> DirectX
        return n


class TextureEngine:
    def __init__(self, size: int = 1024):
        if size < 64 or size & (size - 1):
            raise ValueError("size harus pangkat dua >= 64 (mis. 512, 1024, 2048, 4096)")
        self.size = size
        from . import materials  # noqa: F401  (memicu registrasi)

    # ------------------------------------------------------------------ katalog
    @staticmethod
    def list_materials(category: str | None = None):
        from . import materials  # noqa: F401
        items = registry.REGISTRY.values()
        return [m for m in items if category in (None, m.category)]

    # ------------------------------------------------------------------ generate
    def generate(self, name: str, seed: int = 0, **params) -> Maps:
        from . import materials  # noqa: F401
        if name not in registry.REGISTRY:
            raise KeyError(f"material '{name}' tidak ada. Pilihan: {', '.join(sorted(registry.REGISTRY))}")
        d = registry.REGISTRY[name]
        n = self.size
        out = d.fn(n, seed, **params)
        depth = float(out.get("depth", d.depth))

        h = np.clip(out["height"], 0, 1).astype(np.float32)
        ao = out.get("ao")
        if ao is None:
            ao = ao_from_height(h, depth)
        albedo = np.clip(out["albedo"], 0.0, 1.0).astype(np.float32)
        rough = np.clip(out["roughness"], 0.02, 1.0).astype(np.float32)
        metal = out.get("metallic", 0.0)
        metal = np.broadcast_to(np.asarray(metal, np.float32), (n, n)).copy()
        em = out.get("emissive")
        return Maps(
            name=name, seed=seed, size=n, depth=depth, albedo=albedo, height=h,
            roughness=np.broadcast_to(rough, (n, n)).copy(), metallic=np.clip(metal, 0, 1),
            ao=np.clip(ao, 0, 1).astype(np.float32),
            normal_gl=normal_from_height(h, depth, "gl"),
            emissive=None if em is None else np.clip(em, 0, 1).astype(np.float32),
            params=dict(params),
        )


def seam_score(a: np.ndarray) -> float:
    """Uji tiling. Membandingkan selisih di sambungan wrap (kolom terakhir -> pertama)
    dengan selisih terbesar antar-kolom bertetangga di bagian dalam gambar.

    <= ~1.0 : menyambung (sambungan tidak lebih tajam dari fitur terkeras di dalam gambar)
    >  1.3  : ada sambungan yang terlihat
    Diukur pada kedua sumbu; pola dengan alur tepat di tepi tile tetap lolos.
    """
    def one(x):
        seam = np.abs(x[:, 0] - x[:, -1]).mean()
        inner = np.abs(x[:, 1:] - x[:, :-1]).mean(axis=0)
        return seam / (inner.max() + 1e-9)
    return float(max(one(a), one(a.swapaxes(0, 1))))
