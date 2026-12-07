"""
Build the release archives for Zenodo (or any other archive) into dist/:

    python tools/make_release.py
    -> dist/corrsurf-<version>-source.zip      complete source tree in corrsurf-<version>/
    -> dist/corrsurf-qgis-plugin-<version>.zip installable QGIS plugin

The version is read from corrsurf/__init__.py and checked against the QGIS plugin
metadata, CITATION.cff and .zenodo.json so that all of them agree.
"""
import json
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_qgis_plugin  # noqa: E402

SKIP_DIRS = {"dist", "__pycache__", ".git", ".pytest_cache", "engine"}
SKIP_EXT = (".pyc", ".pyo")


def version() -> str:
    src = open(os.path.join(ROOT, "corrsurf", "__init__.py"), encoding="utf-8").read()
    v = re.search(r'__version__\s*=\s*"([^"]+)"', src).group(1)
    meta = open(os.path.join(ROOT, "qgis_plugin", "corrsurf", "metadata.txt"), encoding="utf-8").read()
    cff = open(os.path.join(ROOT, "CITATION.cff"), encoding="utf-8").read()
    zen = json.load(open(os.path.join(ROOT, ".zenodo.json"), encoding="utf-8"))
    found = {
        "metadata.txt": re.search(r"^version=(.+)$", meta, re.M).group(1).strip(),
        "CITATION.cff": re.search(r"^version:\s*(.+)$", cff, re.M).group(1).strip().strip('"'),
        ".zenodo.json": zen.get("version"),
    }
    bad = {k: x for k, x in found.items() if x != v}
    if bad:
        sys.exit(f"version mismatch: corrsurf/__init__.py has {v}, but {bad}")
    return v


def source_zip(v: str, out: str) -> str:
    path = os.path.join(out, f"corrsurf-{v}-source.zip")
    top = f"corrsurf-{v}"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirs, files in os.walk(ROOT):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for f in sorted(files):
                if f.endswith(SKIP_EXT):
                    continue
                full = os.path.join(dirpath, f)
                z.write(full, os.path.join(top, os.path.relpath(full, ROOT)))
    return path


def main() -> None:
    v = version()
    out = os.path.join(ROOT, "dist")
    os.makedirs(out, exist_ok=True)
    plugin = build_qgis_plugin.build(out)
    named = os.path.join(out, f"corrsurf-qgis-plugin-{v}.zip")
    os.replace(plugin, named)
    print("built", source_zip(v, out))
    print("built", named)


if __name__ == "__main__":
    main()
