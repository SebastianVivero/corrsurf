"""
Command-line batch run from a settings file saved in the GUI:

    python -m corrsurf.cli settings.json results/run1
"""
from __future__ import annotations

import argparse
import sys

from .export import export_all
from .pipeline import Project, Settings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run CorrSurf without the GUI.")
    ap.add_argument("settings", help="settings JSON (File > Save settings in the GUI)")
    ap.add_argument("prefix", help="output path prefix, e.g. results/run1")
    ap.add_argument("--image1", help="override image 1 path")
    ap.add_argument("--image2", help="override image 2 path")
    ap.add_argument("--compute", choices=("cpu", "gpu"), help="override where to match")
    ap.add_argument("--workers", type=int, help="CPU processes (0 = all cores but two)")
    args = ap.parse_args(argv)

    s = Settings.load(args.settings)
    if args.image1:
        s.image1 = args.image1
    if args.image2:
        s.image2 = args.image2
    if args.compute:
        s.compute = args.compute
    if args.workers is not None:
        s.workers = args.workers
    prj = Project(s)
    for w in prj.open_from_settings():
        print("Warning:", w)

    def progress(done, total):
        print(f"\r{done}/{total} points", end="", flush=True)

    if s.coreg_enabled and not s.coreg_transform:
        print("Computing co-registration from stable ground ...")
        cr = prj.coregister(progress=progress)
        print()
        print(cr.report())
        s.coreg_transform = cr.transform.to_dict()
    res = prj.run(progress=progress)
    print()
    print(res.summary())
    for p in export_all(res, args.prefix, prj.image1):
        print("wrote", p)
    prj.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
