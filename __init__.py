"""TextureEngine: generator material PBR prosedural yang seamless.

Contoh:
    from texture_engine import TextureEngine, save_maps
    eng = TextureEngine(2048)
    m = eng.generate("brick_wall", seed=3)
    save_maps(m, "out/brick", normal_format="dx", packs=("orm",))
"""
from .engine import Maps, TextureEngine, seam_score
from .export import PACKS, save_maps

__all__ = ["TextureEngine", "Maps", "save_maps", "seam_score", "PACKS"]
__version__ = "0.1.0"
