"""Write results to CSV, GeoJSON (points and vectors), GeoTIFF and JSON metadata."""
from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os

import numpy as np

from . import __version__
from . import matching as M
from .pipeline import Results
from .raster import RasterImage, write_geotiff

SOFTWARE_NAME = "CorrSurf"

COLUMNS = [
    ("x", "x"), ("y", "y"), ("row", "row"), ("col", "col"),
    ("dx_px", "dx"), ("dy_px", "dy"),
    ("east", "east"), ("north", "north"), ("displacement", "displacement"),
    ("velocity_per_year", "velocity"), ("azimuth_deg", "azimuth"),
    ("peak", "peak"), ("peak_ratio", "peak_ratio"), ("back_error_px", "back_error"),
    ("flag", "flag"),
]


def _table(res: Results, only_valid: bool) -> tuple[list[str], list[list]]:
    rr, cc = np.meshgrid(res.rows, res.cols, indexing="ij")
    src = dict(x=res.x, y=res.y, row=rr, col=cc, dx=res.dx, dy=res.dy, east=res.east,
               north=res.north, displacement=res.displacement, velocity=res.velocity,
               azimuth=res.azimuth, peak=res.peak, peak_ratio=res.peak_ratio, flag=res.flag,
               back_error=res.back_error if res.back_error is not None
               else np.full(res.shape, np.nan))
    sel = res.valid if only_valid else (res.flag != M.NOT_PROCESSED)
    cols = [np.asarray(src[k])[sel] for _, k in COLUMNS]
    header = [h for h, _ in COLUMNS] + ["flag_name"]
    rows = []
    for k in range(int(sel.sum())):
        row = []
        for (h, _), col in zip(COLUMNS, cols):
            v = col[k]
            if h in ("row", "col", "flag"):
                row.append(int(v))
            elif not np.isfinite(v):
                row.append("")
            elif h in ("x", "y"):
                row.append(round(float(v), 3))
            else:
                row.append(round(float(v), 4))
        row.append(M.FLAG_NAMES[int(cols[-1][k])])
        rows.append(row)
    return header, rows


def export_csv(res: Results, path: str, only_valid: bool = False) -> int:
    header, rows = _table(res, only_valid)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return len(rows)


def _crs_member(res: Results):
    if res.epsg:
        return {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{res.epsg}"}}
    return None


def export_geojson(res: Results, path: str, geometry: str = "point",
                   only_valid: bool = True) -> int:
    """Write points (start positions) or vectors (start -> end lines)."""
    header, rows = _table(res, only_valid)
    ix, iy = header.index("x"), header.index("y")
    ie, inn = header.index("east"), header.index("north")
    feats = []
    for row in rows:
        props = {h: v for h, v in zip(header, row) if v != ""}
        x, y = row[ix], row[iy]
        if geometry == "line":
            if row[ie] == "":
                continue
            geom = {"type": "LineString",
                    "coordinates": [[x, y], [round(x + row[ie], 3), round(y + row[inn], 3)]]}
        else:
            geom = {"type": "Point", "coordinates": [x, y]}
        feats.append({"type": "Feature", "geometry": geom, "properties": props})
    fc = {"type": "FeatureCollection", "name": os.path.splitext(os.path.basename(path))[0],
          "features": feats}
    crs = _crs_member(res)
    if crs:
        fc["crs"] = crs
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(fc, fh)
    return len(feats)


GRID_BANDS = ["east", "north", "displacement", "velocity_per_year", "azimuth_deg",
              "peak", "peak_ratio", "flag", "back_error_px"]


def export_grid_tif(res: Results, path: str, like: RasterImage) -> None:
    """Multi-band GeoTIFF on the point grid (one pixel per grid point).

    Displacement bands are NaN where the vector is not valid; ``peak``,
    ``peak_ratio`` and ``flag`` are kept for every processed point.
    """
    v = res.valid
    masked = lambda a: np.where(v, a, np.nan)  # noqa: E731
    processed = res.flag != M.NOT_PROCESSED
    bands = [masked(res.east), masked(res.north), masked(res.displacement),
             masked(res.velocity), masked(res.azimuth),
             np.where(processed, res.peak, np.nan), np.where(processed, res.peak_ratio, np.nan),
             np.where(processed, res.flag, np.nan).astype(np.float32),
             np.where(processed, res.back_error if res.back_error is not None else np.nan, np.nan)]
    write_geotiff(path, bands, GRID_BANDS, res.grid_transform, like)


def metadata(res: Results) -> dict:
    s = res.settings
    return {
        "software": f"{SOFTWARE_NAME} {__version__}",
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "crs": res.crs_name,
        "units": "map units of the CRS (normally metres); velocity per year",
        "time_interval_years": res.dt_years,
        "flags": {str(k): v for k, v in M.FLAG_NAMES.items()},
        "counts": res.counts(),
        "co_registration_applied": res.coreg_applied,
        "settings": s.to_dict(),
        "elapsed_s": round(res.elapsed, 2),
    }


def export_all(res: Results, prefix: str, like: RasterImage) -> list[str]:
    """Write every output format next to each other; returns the file paths."""
    folder = os.path.dirname(os.path.abspath(prefix))
    os.makedirs(folder, exist_ok=True)
    out = []
    p = prefix + ".csv"
    export_csv(res, p)
    out.append(p)
    p = prefix + "_points.geojson"
    export_geojson(res, p, "point")
    out.append(p)
    p = prefix + "_vectors.geojson"
    export_geojson(res, p, "line")
    out.append(p)
    p = prefix + "_grid.tif"
    export_grid_tif(res, p, like)
    out.append(p)
    p = prefix + "_metadata.json"
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(metadata(res), fh, indent=2, default=lambda o: None if (
            isinstance(o, float) and math.isnan(o)) else str(o))
    out.append(p)
    return out
