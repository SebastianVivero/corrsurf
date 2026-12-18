"""
Grid matching workflow: settings, running over a point grid, filtering and
derived quantities (map displacement, velocity, direction).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import threading
import time
import warnings
from dataclasses import asdict, dataclass, field, fields

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import matching as M
from . import parallel
from . import tiles as T
from .coreg import CoregResult, CoregTransform, StablePoints, fit_stable
from .raster import GeoTransform, RasterImage

_ndimage = M.quiet_import("scipy.ndimage") if M.HAS_SCIPY else None  # optional, faster filter
_scipy_gaussian = _ndimage.gaussian_filter if _ndimage is not None else None

DEFAULT_MIN_PEAK = {"NCC": 0.6, "OC": 0.15, "PC": 0.3}
MIN_PARALLEL_POINTS = 1000  # smaller jobs are not worth starting worker processes


class RunCancelled(Exception):
    pass


# ------------------------------------------------------------- settings
@dataclass
class Settings:
    """Everything needed to reproduce a run (saved as JSON)."""

    image1: str = ""
    image2: str = ""
    band1: int = 1
    band2: int = 1
    date1: str = ""  # ISO date of image 1 (YYYY-MM-DD) or ""
    date2: str = ""
    method: str = "NCC"
    block_size: int = 31  # reference block (template), px
    search_size: int = 81  # search window, px (PC: window size)
    grid_spacing: int = 20  # px
    subpixel: str = "gaussian"
    upsample: int = 10  # factor for "intensity" sub-pixel (1/k pixel)
    prefilter: str = "none"  # "none" | "highpass"
    highpass_sigma: float = 5.0  # px
    aoi: list = field(default_factory=list)  # polygon [[x, y], ...] in map coordinates
    min_peak: float = 0.6
    min_peak_ratio: float = 1.0  # 1 = off
    min_displacement_px: float = 0.0  # 0 = off
    max_displacement_px: float = 0.0  # 0 = off
    azimuth_filter: bool = False  # keep only directions from azimuth_min to azimuth_max
    azimuth_min: float = 0.0  # degrees clockwise from north (map grid north)
    azimuth_max: float = 360.0  # a range such as 300 to 60 passes through north
    median_filter: bool = True
    median_window: int = 3
    median_threshold: float = 3.0
    workers: int = 0  # CPU processes: 0 = all cores but two, 1 = one core
    compute: str = "cpu"  # "cpu" | "gpu" (NVIDIA, needs CuPy)
    # back-matching: match image 2 -> image 1 from the found position
    back_matching: bool = False
    back_tolerance: float = 0.5  # px; larger round-trip errors are rejected (0 = off)
    # co-registration from stable ground (see coreg.py)
    coreg_enabled: bool = False  # apply coreg_transform when measuring
    coreg_source: str = "polygon"  # "polygon": grid inside coreg_aoi | "points": coreg_points
    coreg_aoi: list = field(default_factory=list)  # stable area rings (map coordinates)
    coreg_points: list = field(default_factory=list)  # [[x, y], ...] stable points
    coreg_spacing: int = 20  # px, grid spacing inside the stable area
    coreg_method: str = "NCC"
    coreg_block: int = 21
    coreg_search: int = 61
    coreg_min_peak: float = 0.6
    coreg_model: str = "helmert"  # "shift" | "helmert" | "affine"
    coreg_k_sigma: float = 3.0  # automatic outlier rejection: residual > k x RMS (0 = off)
    coreg_max_residual: float = 0.0  # map units (0 = off)
    coreg_exclude: list = field(default_factory=list)  # point indices excluded by hand
    coreg_transform: dict = field(default_factory=dict)  # fitted transformation

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "Settings":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def dt_years(self) -> float | None:
        """Time between the images in years, or None if dates are missing."""
        try:
            d1 = _dt.date.fromisoformat(self.date1)
            d2 = _dt.date.fromisoformat(self.date2)
        except (TypeError, ValueError):
            return None
        days = (d2 - d1).days
        return days / 365.25 if days != 0 else None


# -------------------------------------------------------------- results
@dataclass
class Results:
    settings: Settings
    rows: np.ndarray  # (ny,) grid rows in image-1 pixels
    cols: np.ndarray  # (nx,)
    dx: np.ndarray  # (ny, nx) px, + = right
    dy: np.ndarray  # (ny, nx) px, + = down
    peak: np.ndarray
    peak_ratio: np.ndarray
    raw_flag: np.ndarray  # flags from matching only
    transform: GeoTransform  # image 1
    crs_name: str = ""
    epsg: int | None = None
    elapsed: float = 0.0
    flag: np.ndarray | None = None  # after filtering
    dt_years: float | None = None
    back_error: np.ndarray | None = None  # px round-trip error (NaN = not computed)
    coreg_applied: bool = False
    notes: list = field(default_factory=list)  # how the run was computed (cores, GPU, ...)
    # derived
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    east: np.ndarray | None = None
    north: np.ndarray | None = None
    displacement: np.ndarray | None = None
    velocity: np.ndarray | None = None
    azimuth: np.ndarray | None = None

    @property
    def shape(self):
        return self.dx.shape

    @property
    def valid(self) -> np.ndarray:
        return self.flag == M.OK

    @property
    def grid_transform(self) -> GeoTransform:
        sp = self.settings.grid_spacing
        return self.transform.grid(int(self.rows[0]), int(self.cols[0]), sp)

    def derive(self, dt_years: float | None) -> None:
        cc, rr = np.meshgrid(self.cols, self.rows)
        self.x, self.y = self.transform.to_map(cc + 0.5, rr + 0.5)
        self.east, self.north = self.transform.vector_to_map(self.dx, self.dy)
        self.displacement = np.hypot(self.east, self.north)
        self.azimuth = np.mod(np.degrees(np.arctan2(self.east, self.north)), 360.0)
        self.dt_years = dt_years
        if dt_years:
            self.velocity = self.displacement / dt_years
        else:
            self.velocity = np.full(self.shape, np.nan)

    def auto_arrow_scale(self) -> float:
        """Exaggeration so the 95th-percentile vector is ~1.5 grid spacings long."""
        mag = self.displacement[self.valid]
        if mag.size == 0:
            return 1.0
        p = float(np.percentile(mag, 95))
        spacing = self.settings.grid_spacing * max(self.transform.res)
        return 1.5 * spacing / p if p > 0 else 1.0

    def magnitude(self) -> tuple[np.ndarray, str]:
        """Velocity if dates are known, else displacement, with a label."""
        if self.dt_years:
            return self.velocity, "velocity [m/yr]"
        return self.displacement, "displacement [m]"

    def counts(self) -> dict:
        f = self.flag if self.flag is not None else self.raw_flag
        return {M.FLAG_NAMES[k]: int((f == k).sum()) for k in M.FLAG_NAMES if (f == k).any()}

    def summary(self) -> str:
        f = self.flag
        processed = int((f != M.NOT_PROCESSED).sum())
        nvalid = int((f == M.OK).sum())
        lines = [f"{processed} points matched in {self.elapsed:.1f} s; {nvalid} valid "
                 f"({100.0 * nvalid / max(processed, 1):.0f} %)."]
        if nvalid:
            mag, label = self.magnitude()
            v = mag[f == M.OK]
            lines.append(f"{label}: median {np.median(v):.3g}, 95th pct {np.percentile(v, 95):.3g}, "
                         f"max {v.max():.3g}")
        rej = {k: n for k, n in self.counts().items() if k not in ("valid", "outside AOI")}
        if rej:
            lines.append("Rejected: " + ", ".join(f"{k} {n}" for k, n in rej.items()))
        if self.notes:
            lines.append("Computed with: " + "; ".join(self.notes))
        return "\n".join(lines)


# -------------------------------------------------------------- filters
def normalized_median_test(u, v, valid, size=3, threshold=3.0, eps=0.1):
    """Westerweel & Scarano (2005) normalized median test on a vector grid.

    Returns a boolean array marking outliers among ``valid`` vectors. Vectors
    with fewer than two valid neighbours are not tested.
    """
    size = max(3, int(size) | 1)
    pad = size // 2
    out = np.zeros(u.shape, bool)
    if not valid.any():
        return out
    centre = (size * size) // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        resid = np.zeros(u.shape)
        for comp in (u, v):
            a = np.where(valid, comp, np.nan)
            ap = np.pad(a, pad, constant_values=np.nan)
            nb = sliding_window_view(ap, (size, size)).reshape(a.shape + (size * size,))
            nb = np.delete(nb, centre, axis=-1)
            med = np.nanmedian(nb, axis=-1)
            rm = np.nanmedian(np.abs(nb - med[..., None]), axis=-1)
            r = np.abs(a - med) / (rm + eps)
            resid = np.fmax(resid, np.nan_to_num(r, nan=0.0))
        nvalid = np.isfinite(nb).sum(axis=-1)
    out = valid & (nvalid >= 2) & (resid > threshold)
    return out


FILTER_FIELDS = ("min_peak", "min_peak_ratio", "min_displacement_px", "max_displacement_px",
                 "azimuth_filter", "azimuth_min", "azimuth_max",
                 "median_filter", "median_window", "median_threshold", "back_tolerance")


def apply_filters(res: Results, s: Settings) -> None:
    """Set ``res.flag`` from the raw matching flags and the filter settings."""
    for k in FILTER_FIELDS:  # keep the stored settings in sync for export/metadata
        setattr(res.settings, k, getattr(s, k))
    f = res.raw_flag.copy()
    ok = f == M.OK
    low = ok & ~(res.peak >= s.min_peak)
    f[low] = M.LOWPEAK
    ok &= ~low
    if s.min_peak_ratio > 1.0:
        bad = ok & ~(res.peak_ratio >= s.min_peak_ratio)
        f[bad] = M.LOWRATIO
        ok &= ~bad
    if s.max_displacement_px > 0:
        bad = ok & (np.hypot(res.dx, res.dy) > s.max_displacement_px)
        f[bad] = M.TOOLARGE
        ok &= ~bad
    if res.settings.back_matching and res.back_error is not None and s.back_tolerance > 0:
        bad = ok & np.greater(res.back_error, s.back_tolerance)  # NaN = not checked
        f[bad] = M.BACKMATCH
        ok &= ~bad
    if s.median_filter:
        bad = normalized_median_test(res.dx, res.dy, ok, s.median_window, s.median_threshold)
        f[bad] = M.OUTLIER
        ok &= ~bad
    # Last, so that slow points and other directions still serve as neighbours in the
    # median test: these two select what is shown, they do not judge match quality.
    if s.min_displacement_px > 0:
        bad = ok & (np.hypot(res.dx, res.dy) < s.min_displacement_px)
        f[bad] = M.TOOSMALL
        ok &= ~bad
    if s.azimuth_filter and res.azimuth is not None:
        bad = ok & ~azimuth_in_range(res.azimuth, s.azimuth_min, s.azimuth_max)
        f[bad] = M.AZIMUTH
    res.flag = f


def azimuth_in_range(az, lo: float, hi: float):
    """True where the azimuth ``az`` (degrees, 0-360) lies from ``lo`` to ``hi``.

    The range runs clockwise from ``lo`` to ``hi``; when ``lo`` > ``hi`` it passes
    through north (300 to 60 keeps north-west to north-east). 0 to 360 keeps all.
    """
    az = np.asarray(az, dtype=float)
    lo, hi = float(lo), float(hi)
    if hi - lo >= 360.0:
        return np.isfinite(az)
    lo, hi = lo % 360.0, hi % 360.0
    if lo <= hi:
        return (az >= lo) & (az <= hi)
    return (az >= lo) | (az <= hi)


# ------------------------------------------------------------ preprocess
def gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian filter (SciPy if available, else separable NumPy convolution)."""
    if _scipy_gaussian is not None:
        return _scipy_gaussian(a, sigma, mode="reflect")
    r = max(1, int(math.ceil(4.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.asarray(a, dtype=np.float64)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="symmetric")
        out = sliding_window_view(p, 2 * r + 1, axis=axis) @ k
    return out


def highpass(a: np.ndarray, sigma: float) -> np.ndarray:
    nan = np.isnan(a)
    src = np.where(nan, np.nanmean(a) if (~nan).any() else 0.0, a) if nan.any() else a
    out = (a - gaussian_blur(src, sigma)).astype(np.float32)
    out[nan] = np.nan
    return out


# ------------------------------------------------------------------ AOI
def aoi_rings(aoi) -> list[np.ndarray]:
    """Normalise an AOI to a list of rings (n x 2 arrays, map coordinates).

    Accepts one ring ``[[x, y], ...]`` or several ``[[[x, y], ...], ...]``.
    Rings of all parts and holes are combined with the even-odd rule, so
    multipolygons and polygons with holes work as expected.
    """
    if aoi is None or len(aoi) == 0:
        return []
    first = aoi[0]
    if len(first) == 2 and np.isscalar(first[0]):
        aoi = [aoi]
    rings = [np.asarray(r, dtype=float).reshape(-1, 2) for r in aoi]
    return [r for r in rings if len(r) >= 3]


def points_in_rings(px: np.ndarray, py: np.ndarray, rings) -> np.ndarray:
    """Even-odd point-in-polygon test for many points against many rings."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    inside = np.zeros(px.shape, bool)
    for ring in rings:
        x1, y1 = ring[:, 0], ring[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        for ax, ay, bx, by in zip(x1, y1, x2, y2):
            if ay == by:
                continue
            cross = (ay > py) != (by > py)
            xint = ax + (py - ay) * (bx - ax) / (by - ay)
            inside ^= cross & (px < xint)
    return inside


# --------------------------------------------------------------- project
class Project:
    """Holds the two images, the settings and the latest results."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.image1: RasterImage | None = None
        self.image2: RasterImage | None = None
        self.results: Results | None = None
        self.notes: list = []

    # ------------------------------------------------------------ images
    def close(self):
        for im in (self.image1, self.image2):
            if im is not None:
                im.close()
        self.image1 = self.image2 = None

    def open_image(self, which: int, path: str) -> list[str]:
        img = RasterImage(path)
        if which == 1:
            if self.image1 is not None:
                self.image1.close()
            self.image1, self.settings.image1 = img, path
            self.settings.band1 = min(self.settings.band1, img.count)
        else:
            if self.image2 is not None:
                self.image2.close()
            self.image2, self.settings.image2 = img, path
            self.settings.band2 = min(self.settings.band2, img.count)
        self.results = None
        return self.check_images()

    def open_from_settings(self) -> list[str]:
        self.close()
        s = self.settings
        if s.image1:
            self.image1 = RasterImage(s.image1)
        if s.image2:
            self.image2 = RasterImage(s.image2)
        return self.check_images()

    def check_images(self) -> list[str]:
        """Human-readable warnings about the image pair."""
        msgs = []
        for k, im in ((1, self.image1), (2, self.image2)):
            if im is None:
                continue
            if not im.transform.is_north_up:
                msgs.append(f"Image {k} is rotated; display assumes north-up images.")
            if im.is_geographic:
                msgs.append(f"Image {k} uses geographic coordinates (degrees). Reproject to a "
                            "metric CRS such as UTM for meaningful displacements.")
        if self.image1 is not None and self.image2 is not None:
            mode = self.alignment()
            if mode == "resample":
                msgs.append("Image 2 is on a different pixel grid and will be resampled "
                            "(cubic) onto the grid of image 1.")
            l1, r1, b1, t1 = self.image1.extent
            l2, r2, b2, t2 = self.image2.extent
            if self.image1.same_crs(self.image2) and (min(r1, r2) <= max(l1, l2)
                                                      or min(t1, t2) <= max(b1, b2)):
                msgs.append("The two images do not overlap.")
        return msgs

    def alignment(self) -> str:
        off = self.image1.grid_offset(self.image2)
        if off is None:
            return "resample"
        return "identical" if off == (0, 0) else "offset"

    def ready(self) -> bool:
        return self.image1 is not None and self.image2 is not None

    # -------------------------------------------------------------- grid
    def aoi_pixels(self, s: Settings | None = None) -> list[np.ndarray]:
        """AOI rings in image-1 pixel coordinates (empty list = whole image)."""
        out = []
        for ring in aoi_rings((s or self.settings).aoi):
            col, row = self.image1.transform.to_pixel(ring[:, 0], ring[:, 1])
            out.append(np.column_stack([col, row]))
        return out

    def grid_points(self, s: Settings | None = None):
        """Grid rows, cols (image-1 pixel indices) and the inside-AOI mask."""
        s, im = s or self.settings, self.image1
        sp = max(1, int(s.grid_spacing))
        rings = self.aoi_pixels(s)
        rmin, rmax, cmin, cmax = 0, im.height, 0, im.width
        if rings:
            allp = np.vstack(rings)
            cmin = max(0, int(math.floor(allp[:, 0].min())))
            cmax = min(im.width, int(math.ceil(allp[:, 0].max())) + 1)
            rmin = max(0, int(math.floor(allp[:, 1].min())))
            rmax = min(im.height, int(math.ceil(allp[:, 1].max())) + 1)
        first = lambda lo: sp // 2 + max(0, math.ceil((lo - sp // 2) / sp)) * sp  # noqa: E731
        rows = np.arange(first(rmin), rmax, sp)
        cols = np.arange(first(cmin), cmax, sp)
        if rows.size == 0 or cols.size == 0:
            raise ValueError(self.aoi_problem(s))
        inside = np.ones((rows.size, cols.size), bool)
        if rings:
            cc, rr = np.meshgrid(cols + 0.5, rows + 0.5)
            inside = points_in_rings(cc, rr, rings)
        return rows, cols, inside

    def aoi_problem(self, s: Settings | None = None) -> str:
        """Why the area of interest holds no grid point, in words a user can act on."""
        s, im = s or self.settings, self.image1
        rings = aoi_rings(s.aoi)
        if not rings:
            return "Image 1 is smaller than the grid spacing: reduce Grid spacing."
        allp = np.vstack(rings)
        l, r, b, t = im.extent
        ax0, ax1 = float(allp[:, 0].min()), float(allp[:, 0].max())
        ay0, ay1 = float(allp[:, 1].min()), float(allp[:, 1].max())
        fmt = lambda v: f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.6g}"  # noqa: E731
        if ax1 < l or ax0 > r or ay1 < b or ay0 > t:
            return ("The area of interest does not overlap image 1.\n"
                    f"Area: x {fmt(ax0)} to {fmt(ax1)}, y {fmt(ay0)} to {fmt(ay1)}.\n"
                    f"Image 1: x {fmt(l)} to {fmt(r)}, y {fmt(b)} to {fmt(t)}.\n"
                    "Draw it over image 1, or check the CRS of the polygon layer.")
        res = im.transform.res[0]
        return ("No grid point falls inside the area of interest: it is smaller than the grid "
                f"spacing ({s.grid_spacing} px = {s.grid_spacing * res:g} map units). "
                "Reduce Grid spacing in the Matching tab, or draw a larger area.")

    @staticmethod
    def _pad(s: Settings) -> int:
        pad = M.required_margin(s.method, s.block_size, s.search_size)
        if s.prefilter == "highpass":
            pad += int(math.ceil(3 * s.highpass_sigma))
        if s.back_matching:  # the backward reference block sits at the found position
            pad += s.search_size // 2
        return pad

    def _read_pair(self, s: Settings, r0, c0, nrows, ncols):
        a = self.image1.read(s.band1, r0, c0, nrows, ncols)
        b = self.image2.read_aligned(self.image1, s.band2, r0, c0, nrows, ncols)
        if s.prefilter == "highpass":
            a, b = highpass(a, s.highpass_sigma), highpass(b, s.highpass_sigma)
        return a, b

    # ---------------------------------------------------- co-registration
    @staticmethod
    def active_transform(s: Settings) -> CoregTransform | None:
        return CoregTransform.from_dict(s.coreg_transform) if s.coreg_enabled else None

    def _predicted_offsets(self, t: CoregTransform, rr, cc):
        """Integer (row, col) position change predicted by the co-registration."""
        tr = self.image1.transform
        x1, y1 = tr.to_map(np.asarray(cc) + 0.5, np.asarray(rr) + 0.5)
        col, row = tr.to_pixel(*t.apply(x1, y1))
        return (np.rint(row - (np.asarray(rr) + 0.5)).astype(int),
                np.rint(col - (np.asarray(cc) + 0.5)).astype(int))

    def _correct(self, t: CoregTransform, rr, cc, dx, dy):
        """Raw pixel displacements -> displacements in the start system."""
        tr = self.image1.transform
        x2, y2 = tr.to_map(np.asarray(cc) + 0.5 + dx, np.asarray(rr) + 0.5 + dy)
        col, row = tr.to_pixel(*t.inverse(x2, y2))
        return col - (np.asarray(cc) + 0.5), row - (np.asarray(rr) + 0.5)

    def coregister(self, progress=None, cancel: threading.Event | None = None) -> CoregResult:
        """Match the stable points and fit the co-registration transformation."""
        if not self.ready():
            raise RuntimeError("Load both images first.")
        s = Settings.from_dict(self.settings.to_dict())
        M.validate_sizes(s.coreg_method, s.coreg_block, s.coreg_search)
        self.notes = []
        tr = self.image1.transform
        if s.coreg_source == "points":
            xy = np.asarray(s.coreg_points, float).reshape(-1, 2)
            if xy.size == 0:
                raise ValueError("No stable points given.")
            col, row = tr.to_pixel(xy[:, 0], xy[:, 1])
            rr, cc = np.floor(row).astype(int), np.floor(col).astype(int)
        else:
            if not aoi_rings(s.coreg_aoi):
                raise ValueError("Draw or choose a stable area first.")
            g = Settings.from_dict({**s.to_dict(), "aoi": s.coreg_aoi,
                                    "grid_spacing": s.coreg_spacing})
            rows, cols, inside = self.grid_points(g)
            ii, jj = np.nonzero(inside)
            rr, cc = rows[ii], cols[jj]
            if rr.size == 0:
                raise ValueError("The stable area contains no grid points.")
        ms = Settings.from_dict({**s.to_dict(), "method": s.coreg_method,
                                 "block_size": s.coreg_block, "search_size": s.coreg_search})
        out = self._match_points(ms, rr, cc, back=s.back_matching, progress=progress, cancel=cancel)
        x1, y1 = tr.to_map(cc + 0.5, rr + 0.5)
        x2, y2 = tr.to_map(cc + 0.5 + out["dx"], rr + 0.5 + out["dy"])
        pts = StablePoints(np.asarray(x1, float), np.asarray(y1, float), np.asarray(x2, float),
                           np.asarray(y2, float), out["flag"], out["peak"], out["back_error"])
        res = fit_stable(pts, s.coreg_model, s.coreg_min_peak,
                         s.back_tolerance if s.back_matching else 0.0,
                         s.coreg_k_sigma, s.coreg_max_residual, s.coreg_exclude)
        self.coreg = res
        return res

    def refit_coregistration(self) -> CoregResult | None:
        """Re-fit the last co-registration with the current settings (no re-matching)."""
        cr = getattr(self, "coreg", None)
        if cr is None:
            return None
        s = self.settings
        self.coreg = fit_stable(cr.points, s.coreg_model, s.coreg_min_peak,
                                s.back_tolerance if s.back_matching else 0.0,
                                s.coreg_k_sigma, s.coreg_max_residual, s.coreg_exclude)
        return self.coreg

    # ------------------------------------------------------------ matching
    def _match_points(self, s: Settings, rr, cc, off_r=None, off_c=None, back=False,
                      progress=None, cancel: threading.Event | None = None) -> dict:
        """Match arbitrary points (image-1 pixel rows/cols), tile by tile.

        Tiles go to the GPU (``compute="gpu"``), to worker processes on several
        CPU cores (``workers`` > 1) or are matched in this process. All paths
        give the same results. ``off_r``/``off_c`` shift the search windows
        (predicted displacement); returned ``dx``/``dy`` are raw pixel
        displacements (offsets included).
        """
        rr, cc = np.asarray(rr, int), np.asarray(cc, int)
        n = rr.size
        out = T.empty_result(n)
        if n == 0:
            return out
        off_r = np.zeros(n, int) if off_r is None else np.asarray(off_r, int)
        off_c = np.zeros(n, int) if off_c is None else np.asarray(off_c, int)
        s = Settings.from_dict({**s.to_dict(), "back_matching": bool(back)})
        pad = self._pad(s) + int(max(np.abs(off_r).max(), np.abs(off_c).max()))
        params = dict(method=s.method, block=s.block_size, search=s.search_size,
                      subpixel=s.subpixel, upsample=s.upsample, back=bool(back))
        done = [0]

        def store(idx, res):
            for key in out:
                out[key][idx] = res[key]
            done[0] += len(idx)
            if progress is not None:
                progress(done[0], n)

        def read(idx):
            r0, c0, nr, nc = T.window(rr[idx], cc[idx], pad)
            a, b = self._read_pair(s, r0, c0, nr, nc)
            return dict(a=a, b=b, r=rr[idx] - r0, c=cc[idx] - c0, off_r=off_r[idx],
                        off_c=off_c[idx], **params)

        def check_cancel():
            if cancel is not None and cancel.is_set():
                raise RunCancelled()

        todo = np.arange(n)  # points still to be matched
        if s.compute == "gpu":
            from . import gpu

            ok, why = gpu.available()
            if ok:
                left = T.make_tiles(rr, cc, T.tile_size_for(rr, cc, 1, gpu=True))

                def on_batch(k):  # within a tile: progress and cancel per batch
                    check_cancel()
                    if progress is not None:
                        progress(done[0] + k, n)

                try:
                    while left:
                        check_cancel()
                        store(left[0], gpu.match_tile(on_batch=on_batch, **read(left[0])))
                        left.pop(0)
                except RunCancelled:
                    raise
                except Exception as exc:  # out of GPU memory, CUDA library problems ...
                    if left:
                        self._note(f"GPU failed ({type(exc).__name__}: {exc}); the CPU was used"
                                   + (" for the rest." if done[0] else "."))
                        todo = np.concatenate(left)
                finally:
                    gpu.release_memory()
                if not left:
                    self._note(f"GPU: {gpu.device_name()}")
                    return out
            else:
                self._note(f"GPU not available ({why}); the CPU was used.")

        workers = parallel.resolve_workers(s.workers)
        tiles = [todo[t] for t in T.make_tiles(rr[todo], cc[todo],
                                               T.tile_size_for(rr[todo], cc[todo], workers))]
        remaining = tiles
        if workers > 1 and len(tiles) > 1 and (todo.size >= MIN_PARALLEL_POINTS
                                               or parallel.pool_warm(workers)):
            try:
                pool = parallel.get_pool(workers)
                remaining = parallel.run_tiles(pool, tiles, read, store, cancel)
                self._note(f"{workers} CPU processes" + (
                    "; a worker process stopped, the rest was matched on one core"
                    if remaining else ""))
            except parallel.PoolUnavailable as exc:
                self._note(f"Parallel processing unavailable ({exc}); one CPU core was used.")
                remaining = tiles
        elif workers > 1:
            self._note("Small job: matched on one CPU core.")
        for idx in remaining:
            check_cancel()
            store(idx, T.match_tile(**read(idx)))
        check_cancel()
        return out

    def _note(self, msg: str) -> None:
        if msg not in self.notes:
            self.notes.append(msg)

    # --------------------------------------------------------------- run
    def run(self, progress=None, cancel: threading.Event | None = None) -> Results:
        """Match every grid point inside the AOI. ``progress(done, total)``."""
        if not self.ready():
            raise RuntimeError("Load both images first.")
        s = Settings.from_dict(self.settings.to_dict())  # snapshot: GUI edits can't interfere
        M.validate_sizes(s.method, s.block_size, s.search_size)
        self.notes = []
        t0 = time.time()
        t = self.active_transform(s)
        if s.coreg_enabled and t is None:
            raise ValueError("Co-registration is switched on but has not been computed.")
        rows, cols, inside = self.grid_points(s)
        ny, nx = inside.shape
        ii, jj = np.nonzero(inside)
        rr, cc = rows[ii], cols[jj]
        off_r = off_c = None
        if t is not None:
            off_r, off_c = self._predicted_offsets(t, rr, cc)
        out = self._match_points(s, rr, cc, off_r, off_c, back=s.back_matching,
                                 progress=progress, cancel=cancel)
        ddx, ddy = out["dx"], out["dy"]
        if t is not None:
            ddx, ddy = self._correct(t, rr, cc, ddx.astype(float), ddy.astype(float))

        def grid(vals, fill=np.nan, dtype=np.float32):
            a = np.full((ny, nx), fill, dtype)
            a[ii, jj] = vals
            return a

        flag = np.full((ny, nx), M.NOT_PROCESSED, np.int8)
        flag[ii, jj] = out["flag"]
        res = Results(settings=s, rows=rows, cols=cols, dx=grid(ddx), dy=grid(ddy),
                      peak=grid(out["peak"]), peak_ratio=grid(out["ratio"]), raw_flag=flag,
                      transform=self.image1.transform, crs_name=self.image1.crs_name,
                      epsg=self.image1.epsg, elapsed=time.time() - t0,
                      back_error=grid(out["back_error"]), coreg_applied=t is not None,
                      notes=list(self.notes))
        res.derive(s.dt_years())
        apply_filters(res, s)
        self.results = res
        return res

    def refilter(self) -> None:
        """Re-apply filters and dates to the current results (no re-matching)."""
        if self.results is None:
            return
        self.results.settings.date1 = self.settings.date1
        self.results.settings.date2 = self.settings.date2
        self.results.derive(self.settings.dt_years())
        apply_filters(self.results, self.settings)

    # -------------------------------------------------------- test point
    def test_point(self, x: float, y: float) -> dict:
        """Match one point (map coordinates) and return everything for display.

        ``result`` holds the match relative to the search-window centre (what
        the correlation surface shows); ``dx``/``dy`` are the final pixel
        displacements (co-registration applied), ``dx_raw``/``dy_raw`` the
        uncorrected ones.
        """
        if not self.ready():
            raise RuntimeError("Load both images first.")
        s = self.settings
        M.validate_sizes(s.method, s.block_size, s.search_size)
        t = self.active_transform(s)
        col, row = self.image1.transform.to_pixel(x, y)
        r, c = int(math.floor(row)), int(math.floor(col))
        orr = occ = 0
        if t is not None:
            o_r, o_c = self._predicted_offsets(t, np.array([r]), np.array([c]))
            orr, occ = int(o_r[0]), int(o_c[0])
        pad = self._pad(s) + max(abs(orr), abs(occ))
        if not s.back_matching:
            pad += s.search_size // 2  # room for an optional back-match below
        a, b = self._read_pair(s, r - pad, c - pad, 2 * pad + 1, 2 * pad + 1)
        pa, pb = M.prepare(a, s.method), M.prepare(b, s.method)
        m = M.match_point(pa, pb, pad, pad, s.method, s.block_size, s.search_size,
                          s.subpixel, keep_surface=True, search_center=(pad + orr, pad + occ),
                          raw1=a, raw2=b, upsample=s.upsample)
        ref_size, search_size = M.chip_sizes(s.method, s.block_size, s.search_size)
        dxr, dyr = m.dx + occ, m.dy + orr
        back = float("nan")
        if s.back_matching and m.flag == M.OK:
            ir, ic = int(round(dyr)), int(round(dxr))
            mb = M.match_point(pb, pa, pad + ir, pad + ic, s.method, s.block_size,
                               s.search_size, s.subpixel, search_center=(pad, pad),
                               raw1=b, raw2=a, upsample=s.upsample)
            if mb.flag == M.OK:
                back = math.hypot(mb.dx - ic + dxr, mb.dy - ir + dyr)
            elif mb.flag != M.NODATA:
                back = float("inf")
        dxc, dyc = dxr, dyr
        if t is not None and np.isfinite(dxr):
            cx, cy = self._correct(t, np.array([r]), np.array([c]), np.array([dxr]), np.array([dyr]))
            dxc, dyc = float(cx[0]), float(cy[0])
        tr = self.image1.transform
        east, north = tr.vector_to_map(dxc, dyc)
        dt = s.dt_years()
        disp = math.hypot(east, north) if np.isfinite(east) else float("nan")
        return dict(
            result=m, row=r, col=c, offset=(orr, occ),
            x=tr.to_map(c + 0.5, r + 0.5)[0], y=tr.to_map(c + 0.5, r + 0.5)[1],
            ref_chip=M.extract(a, pad, pad, ref_size),
            search_chip=M.extract(b, pad + orr, pad + occ, search_size),
            ref_size=ref_size, search_size=search_size,
            dx_raw=dxr, dy_raw=dyr, dx=dxc, dy=dyc, back_error=back,
            coreg_applied=t is not None,
            east=east, north=north, displacement=disp,
            velocity=disp / dt if dt else float("nan"),
            azimuth=float(np.mod(np.degrees(np.arctan2(east, north)), 360)) if np.isfinite(east) else float("nan"),
        )
