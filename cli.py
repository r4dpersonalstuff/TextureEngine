"""Command line: python -m texture_engine <perintah>."""
from __future__ import annotations

import argparse
import ast
import os
import sys
import time

from . import registry
from .engine import TextureEngine, seam_score
from .export import PACKS, save_maps


def _parse_params(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--param harus berbentuk kunci=nilai, dapat: {it}")
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def _packs(s):
    if not s or s == "none":
        return ()
    ps = tuple(p.strip() for p in s.split(",") if p.strip())
    for p in ps:
        if p not in PACKS:
            raise SystemExit(f"pack tidak dikenal '{p}'. Pilihan: {', '.join(PACKS)}")
    return ps


def _render_one(eng, name, seed, out_root, args, params, tag=None):
    from .preview import contact_sheet
    t = time.time()
    m = eng.generate(name, seed=seed, **params)
    base = f"{name}{tag or ''}"
    folder = os.path.join(out_root, name)
    files = save_maps(m, folder, base, normal_format=args.normal, packs=_packs(args.pack))
    if not args.no_preview:
        sheet = contact_sheet(m)
        pf = os.path.join(folder, f"{base}_preview.png")
        sheet.save(pf)
        files.append(pf)
    print(f"  {base:28s} seed={seed:<4d} {len(files):2d} file  {time.time() - t:5.1f}s  -> {folder}")
    return m


def cmd_list(args):
    eng = TextureEngine(256)
    for cat, label in registry.CATEGORIES.items():
        items = eng.list_materials(cat)
        if not items:
            continue
        print(f"\n[{label}]")
        for m in items:
            ps = ", ".join(f"{k}={v!r}" for k, v in m.params.items())
            print(f"  {m.name:16s} {m.description}")
            if ps:
                print(f"  {'':16s} parameter: {ps}")


def cmd_render(args):
    eng = TextureEngine(args.size)
    params = _parse_params(args.param)
    names = [args.material]
    os.makedirs(args.out, exist_ok=True)
    print(f"TextureEngine {args.size}px -> {args.out}")
    for n in names:
        _render_one(eng, n, args.seed, args.out, args, params)


def cmd_batch(args):
    eng = TextureEngine(args.size)
    mats = eng.list_materials(args.category)
    if args.only:
        mats = [m for m in mats if m.name in args.only]
    print(f"Batch {len(mats)} material x {args.variants} varian @ {args.size}px -> {args.out}")
    for m in mats:
        for v in range(args.variants):
            tag = f"_v{v + 1:02d}" if args.variants > 1 else ""
            _render_one(eng, m.name, args.seed + v, args.out, args, {}, tag)


def cmd_catalog(args):
    import numpy as np
    from PIL import Image
    from .preview import render_sphere, _label
    eng = TextureEngine(args.size)
    mats = eng.list_materials(args.category)
    tiles = []
    for m in mats:
        r = eng.generate(m.name, seed=args.seed)
        im = Image.fromarray((render_sphere(r, args.cell) * 255 + 0.5).astype(np.uint8))
        _label(im, m.title, (8, 8))
        tiles.append(im)
        print(f"  {m.name}")
    cols = args.cols
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * args.cell, rows * args.cell), (20, 20, 24))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * args.cell, (i // cols) * args.cell))
    sheet.save(args.out)
    print(f"Katalog: {args.out}")


def cmd_selftest(args):
    import numpy as np
    eng = TextureEngine(args.size)
    bad = 0
    print(f"Selftest {args.size}px (seamless, NaN, rentang nilai)")
    for m in eng.list_materials():
        r = eng.generate(m.name, seed=7)
        maps = {"albedo": r.albedo[..., 0], "height": r.height, "normal": r.normal_gl[..., 0],
                "roughness": r.roughness, "ao": r.ao}
        worst = max(seam_score(a) for a in maps.values())
        finite = all(np.isfinite(a).all() for a in (r.albedo, r.height, r.roughness, r.ao, r.normal_gl))
        ok = worst <= 1.3 and finite and r.albedo.max() > 0.05
        bad += not ok
        print(f"  {'OK ' if ok else 'GAGAL'} {m.name:16s} seam={worst:4.2f}")
    print("Semua lolos." if not bad else f"{bad} material gagal.")
    return 1 if bad else 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="texture_engine", description="Generator material PBR seamless.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, out_default="out"):
        sp.add_argument("--size", type=int, default=1024, help="resolusi tile, pangkat dua (default 1024)")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--out", default=out_default)
        sp.add_argument("--normal", choices=["gl", "dx"], default="gl",
                        help="gl = Unity/Blender/Godot (Y+), dx = Unreal (Y-)")
        sp.add_argument("--pack", default="orm",
                        help=f"packed map, pisahkan koma: {','.join(PACKS)} atau 'none'")
        sp.add_argument("--no-preview", action="store_true", help="lewati lembar preview")

    s = sub.add_parser("list", help="daftar material dan parameternya")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("render", help="render satu material")
    s.add_argument("material")
    s.add_argument("--param", action="append", metavar="K=V", help="override parameter, mis. --param rust_amount=0.8")
    common(s)
    s.set_defaults(fn=cmd_render)

    s = sub.add_parser("batch", help="render banyak material / varian sekaligus")
    s.add_argument("--category", choices=list(registry.CATEGORIES), default=None)
    s.add_argument("--only", nargs="*", help="batasi ke material tertentu")
    s.add_argument("--variants", type=int, default=1, help="jumlah varian (seed berurutan)")
    common(s)
    s.set_defaults(fn=cmd_batch)

    s = sub.add_parser("catalog", help="gambar katalog sphere semua material")
    s.add_argument("--category", choices=list(registry.CATEGORIES), default=None)
    s.add_argument("--size", type=int, default=1024)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--cell", type=int, default=384)
    s.add_argument("--cols", type=int, default=4)
    s.add_argument("--out", default="catalog.png")
    s.set_defaults(fn=cmd_catalog)

    s = sub.add_parser("selftest", help="uji seamless dan sanity semua material")
    s.add_argument("--size", type=int, default=256)
    s.set_defaults(fn=cmd_selftest)

    args = p.parse_args(argv)
    try:
        rc = args.fn(args)
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
