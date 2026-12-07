"""
Build the installable QGIS plugin CorrSurf (zip) from the plugin sources and the engine.

    python tools/build_qgis_plugin.py            # -> dist/corrsurf.zip
    python tools/build_qgis_plugin.py --dest DIR # also unpack into DIR (e.g. your QGIS plugins folder)

The engine modules of the standalone package (corrsurf/*.py) are copied into
``corrsurf/engine`` so the plugin is self-contained.
"""
import argparse
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "qgis_plugin", "corrsurf")
ENGINE = ["__init__.py", "matching.py", "pipeline.py", "raster.py", "export.py", "coreg.py",
          "tiles.py", "parallel.py", "gpu.py"]


def build(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    zpath = os.path.join(out_dir, "corrsurf.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirs, files in os.walk(SRC):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "engine")]
            for f in sorted(files):
                if f.endswith(".pyc"):
                    continue
                full = os.path.join(dirpath, f)
                z.write(full, os.path.join("corrsurf", os.path.relpath(full, SRC)))
        for f in ENGINE:
            z.write(os.path.join(ROOT, "corrsurf", f), os.path.join("corrsurf", "engine", f))
    return zpath


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "dist"), help="output folder for the zip")
    ap.add_argument("--dest", help="also unpack the plugin into this folder")
    args = ap.parse_args()
    z = build(args.out)
    print("built", z)
    if args.dest:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(args.dest)
        print("installed into", os.path.join(args.dest, "corrsurf"))
