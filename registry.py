"""Registry material: dekorator @material mendaftarkan resep ke engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

REGISTRY: dict[str, "MaterialDef"] = {}

CATEGORIES = {
    "nature": "Alam",
    "building": "Bangunan",
    "metal_fabric": "Logam & Kain",
    "scifi": "Sci-Fi / Fantasy",
}


@dataclass
class MaterialDef:
    name: str
    category: str
    title: str
    fn: Callable
    depth: float = 0.05
    description: str = ""
    params: dict = field(default_factory=dict)


def material(name: str, category: str, title: str, depth: float = 0.05, description: str = ""):
    """Daftarkan resep. Fungsi menerima (n, seed, **params) dan mengembalikan dict peta."""
    def deco(fn):
        import inspect
        sig = inspect.signature(fn)
        params = {k: v.default for k, v in sig.parameters.items()
                  if k not in ("n", "seed") and v.default is not inspect._empty}
        REGISTRY[name] = MaterialDef(name, category, title, fn, depth, description or (fn.__doc__ or "").strip(), params)
        return fn
    return deco
