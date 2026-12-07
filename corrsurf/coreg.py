"""
Co-registration from stable ground.

Features on stable ground are matched between the two images. From their
positions a 2-D transformation from the start system (image 1) to the end
system (image 2) is fitted by least squares:

* ``shift``   - 2 parameters (dx, dy)
* ``helmert`` - 4 parameters: shift, scale and rotation (similarity transform)
* ``affine``  - 6 parameters: shift, two scales, rotation and shear

The transformation is written about the centroid ``(x0, y0)`` of the points
used, so the reported shift is the misregistration at the centre of the
stable area (not at the coordinate origin)::

    x' = x0 + tx + a (x - x0) + b (y - y0)
    y' = y0 + ty + c (x - x0) + d (y - y0)

For the Helmert model ``a = d = s cos(theta)`` and ``c = -b = s sin(theta)``,
with ``theta`` counter-clockwise positive (map axes x = east, y = north).
During the displacement measurement every point found in image 2 is mapped
back into the start system with the inverse transformation, so the results
are free of the misregistration.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np

MODELS = {
    "shift": "Shift only (2 parameters)",
    "helmert": "Helmert: shift, scale, rotation (4 parameters)",
    "affine": "Affine (6 parameters)",
}
MIN_POINTS = {"shift": 1, "helmert": 2, "affine": 3}
N_PARAMS = {"shift": 2, "helmert": 4, "affine": 6}


@dataclass
class CoregTransform:
    model: str = "helmert"
    x0: float = 0.0
    y0: float = 0.0
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    tx: float = 0.0
    ty: float = 0.0
    std: dict = field(default_factory=dict)  # standard deviations of the parameters

    # ------------------------------------------------------------ mapping
    def apply(self, x, y):
        """Start system (image 1) -> end system (image 2)."""
        X, Y = np.asarray(x, float) - self.x0, np.asarray(y, float) - self.y0
        return (self.x0 + self.tx + self.a * X + self.b * Y,
                self.y0 + self.ty + self.c * X + self.d * Y)

    def inverse(self, x, y):
        """End system (image 2) -> start system (image 1)."""
        U = np.asarray(x, float) - self.x0 - self.tx
        V = np.asarray(y, float) - self.y0 - self.ty
        det = self.a * self.d - self.b * self.c
        return (self.x0 + (self.d * U - self.b * V) / det,
                self.y0 + (-self.c * U + self.a * V) / det)

    # ------------------------------------------------------- parameters
    @property
    def scale(self) -> float:
        return math.sqrt(abs(self.a * self.d - self.b * self.c))

    @property
    def rotation_deg(self) -> float:
        """Rotation, counter-clockwise positive (mean of both axes for affine)."""
        return math.degrees(math.atan2(self.c - self.b, self.a + self.d))

    @property
    def scales_xy(self) -> tuple[float, float]:
        return math.hypot(self.a, self.c), math.hypot(self.b, self.d)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "CoregTransform | None":
        if not d:
            return None
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in names})


# ------------------------------------------------------------------ fitting
def fit_transform(x1, y1, x2, y2, model: str = "helmert") -> tuple[CoregTransform, np.ndarray, np.ndarray]:
    """Least-squares fit; returns (transform, residual_x, residual_y).

    Residuals are observed minus predicted end positions (map units).
    """
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))
    n = x1.size
    if n < MIN_POINTS[model]:
        raise ValueError(f"The {model} model needs at least {MIN_POINTS[model]} points "
                         f"({n} available).")
    x0, y0 = float(x1.mean()), float(y1.mean())
    X, Y, U, V = x1 - x0, y1 - y0, x2 - x0, y2 - y0
    if model == "shift":
        A = np.zeros((2 * n, 2))
        A[0::2, 0] = 1
        A[1::2, 1] = 1
        L = np.empty(2 * n)
        L[0::2], L[1::2] = U - X, V - Y
        p, names = _lsq(A, L), ("tx", "ty")
        t = CoregTransform("shift", x0, y0, 1.0, 0.0, 0.0, 1.0, p[0], p[1])
    elif model == "helmert":
        A = np.zeros((2 * n, 4))
        A[0::2] = np.column_stack([X, -Y, np.ones(n), np.zeros(n)])
        A[1::2] = np.column_stack([Y, X, np.zeros(n), np.ones(n)])
        L = np.empty(2 * n)
        L[0::2], L[1::2] = U, V
        p, names = _lsq(A, L), ("p", "q", "tx", "ty")
        t = CoregTransform("helmert", x0, y0, p[0], -p[1], p[1], p[0], p[2], p[3])
    elif model == "affine":
        A = np.zeros((2 * n, 6))
        A[0::2, 0], A[0::2, 1], A[0::2, 2] = X, Y, 1
        A[1::2, 3], A[1::2, 4], A[1::2, 5] = X, Y, 1
        L = np.empty(2 * n)
        L[0::2], L[1::2] = U, V
        p, names = _lsq(A, L), ("a", "b", "tx", "c", "d", "ty")
        t = CoregTransform("affine", x0, y0, p[0], p[1], p[3], p[4], p[2], p[5])
    else:
        raise ValueError(f"Unknown model {model!r}")
    px, py = t.apply(x1, y1)
    vx, vy = x2 - px, y2 - py
    # parameter precision
    dof = 2 * n - A.shape[1]
    if dof > 0:
        s0 = math.sqrt(float((vx ** 2).sum() + (vy ** 2).sum()) / dof)
        cov = s0 ** 2 * np.linalg.pinv(A.T @ A)
        sd = dict(zip(names, np.sqrt(np.clip(np.diag(cov), 0, None)).tolist()))
        sd["sigma0"] = s0
        if model == "helmert":
            sd["scale"] = math.hypot(sd["p"], sd["q"]) / math.sqrt(2)
            sd["rotation_deg"] = math.degrees(sd["scale"] / max(t.scale, 1e-12))
        t.std = sd
    return t, vx, vy


def _lsq(A, L):
    p, *_ = np.linalg.lstsq(A, L, rcond=None)
    return p


@dataclass
class StablePoints:
    """Matched stable points (map coordinates); x2/y2 are NaN where matching failed."""

    x1: np.ndarray
    y1: np.ndarray
    x2: np.ndarray
    y2: np.ndarray
    flag: np.ndarray  # matching flag (0 = ok)
    peak: np.ndarray
    back_error: np.ndarray  # px, NaN if back-matching was not run

    def __len__(self):
        return len(self.x1)


@dataclass
class CoregResult:
    """Stable points, the fitted transformation and the residuals."""

    transform: CoregTransform
    points: StablePoints
    status: list  # per point: "used", "outlier (auto)", "excluded (manual)", "low correlation", ...
    vx: np.ndarray  # residuals (observed - predicted), NaN if not matched
    vy: np.ndarray
    units: str = "m"

    x1 = property(lambda self: self.points.x1)
    y1 = property(lambda self: self.points.y1)
    x2 = property(lambda self: self.points.x2)
    y2 = property(lambda self: self.points.y2)
    peak = property(lambda self: self.points.peak)

    @property
    def used(self) -> np.ndarray:
        return np.array([s == "used" for s in self.status], bool)

    def stats(self) -> dict:
        u = self.used
        vx, vy = self.vx[u], self.vy[u]
        vxy = np.hypot(vx, vy)
        return dict(
            n_used=int(u.sum()), n_total=len(self.status),
            n_matched=int(np.isfinite(self.x2).sum()),
            mean_abs=(float(np.mean(np.abs(vx))), float(np.mean(np.abs(vy))), float(np.mean(vxy))),
            rms=(float(np.sqrt(np.mean(vx ** 2))), float(np.sqrt(np.mean(vy ** 2))),
                 float(np.sqrt(np.mean(vxy ** 2)))),
        )

    def summary(self) -> str:
        t, st = self.transform, self.stats()
        txt = (f"{MODELS[t.model].split(':')[0].split(' (')[0]}: {st['n_used']} of {st['n_total']} "
               f"points used, RMS {st['rms'][2]:.3g} {self.units}; shift {t.tx:+.3f} / {t.ty:+.3f} "
               f"{self.units}")
        if t.model != "shift":
            txt += f", scale {t.scale:.6f}, rotation {t.rotation_deg:+.5f}\u00b0"
        return txt

    def report(self) -> str:
        """Text report in the style of the CIAS log."""
        t, st, u = self.transform, self.stats(), self.units
        sd = t.std or {}

        def pm(key, fmt="{:.3g}"):
            return f"  (\u00b1 {fmt.format(sd[key])})" if key in sd else ""

        lines = [
            f"Co-registration model: {MODELS[t.model]}",
            f"Points: {st['n_total']} stable points, {st['n_matched']} matched, {st['n_used']} used",
            f"Reference point (centroid) X, Y [{u}]      : {t.x0:.3f}  {t.y0:.3f}",
        ]
        if t.model == "helmert":
            lines += [f"Scale start system -> end system          : {t.scale:.8f}{pm('scale')}",
                      f"Rotation start system -> end system [deg] : {t.rotation_deg:.8f}"
                      f"{pm('rotation_deg')}  (counter-clockwise positive)"]
        elif t.model == "affine":
            sx, sy = t.scales_xy
            lines += [f"Scale x, y start system -> end system     : {sx:.8f}  {sy:.8f}",
                      f"Mean rotation [deg]                       : {t.rotation_deg:.8f}"
                      "  (counter-clockwise positive)",
                      f"Matrix a b / c d                          : {t.a:.8f} {t.b:.8f} / "
                      f"{t.c:.8f} {t.d:.8f}"]
        lines += [
            f"Shift dx dy [{u}]                          : {t.tx:.6f}  {t.ty:.6f}"
            + (f"  (\u00b1 {sd['tx']:.3g}, {sd['ty']:.3g})" if "tx" in sd else ""),
            "",
            f"Residuals mean(abs) x, y, xy [{u}] : {st['mean_abs'][0]:.6f}  {st['mean_abs'][1]:.6f}  "
            f"{st['mean_abs'][2]:.6f}",
            f"Residuals       RMS x, y, xy [{u}] : {st['rms'][0]:.6f}  {st['rms'][1]:.6f}  {st['rms'][2]:.6f}",
            "",
            f"{'Point':>6} {'X':>14} {'Y':>14} {'Residual-x':>12} {'Residual-y':>12} {'peak':>7}  status",
        ]
        for i in range(len(self.status)):
            rx = f"{self.vx[i]:12.4f}" if np.isfinite(self.vx[i]) else f"{'':>12}"
            ry = f"{self.vy[i]:12.4f}" if np.isfinite(self.vy[i]) else f"{'':>12}"
            pk = f"{self.peak[i]:7.3f}" if np.isfinite(self.peak[i]) else f"{'':>7}"
            lines.append(f"{i + 1:6d} {self.x1[i]:14.3f} {self.y1[i]:14.3f} {rx} {ry} {pk}  {self.status[i]}")
        return "\n".join(lines)

    def write_csv(self, path: str) -> None:
        import csv

        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["point", "x", "y", "x_end", "y_end", "residual_x", "residual_y",
                        "residual", "peak", "status"])
            for i in range(len(self.status)):
                vals = [self.x2[i], self.y2[i], self.vx[i], self.vy[i],
                        math.hypot(self.vx[i], self.vy[i]), self.peak[i]]
                w.writerow([i + 1, round(float(self.x1[i]), 3), round(float(self.y1[i]), 3)]
                           + ["" if not np.isfinite(v) else round(float(v), 5) for v in vals]
                           + [self.status[i]])


def fit_stable(pts: StablePoints, model: str = "helmert", min_peak: float = 0.0,
               back_tolerance: float = 0.0, k_sigma: float = 3.0, max_residual: float = 0.0,
               exclude=()) -> CoregResult:
    """Select good stable points and fit the transformation (no re-matching).

    ``exclude`` holds 0-based indices of points excluded by hand.
    """
    from .matching import FLAG_NAMES, OK

    n = len(pts)
    status = []
    cand = np.zeros(n, bool)
    for i in range(n):
        if pts.flag[i] != OK or not np.isfinite(pts.x2[i]):
            status.append(FLAG_NAMES.get(int(pts.flag[i]), "not matched"))
        elif not pts.peak[i] >= min_peak:
            status.append("low correlation")
        elif back_tolerance > 0 and pts.back_error[i] > back_tolerance:  # NaN = not checked
            status.append("back-matching mismatch")
        else:
            status.append("ok")
            cand[i] = True
    manual = np.zeros(n, bool)
    for i in exclude or ():
        if 0 <= int(i) < n:
            manual[int(i)] = True
    t, vx, vy, used, auto = robust_fit(pts.x1, pts.y1, pts.x2, pts.y2, cand, model, k_sigma,
                                       max_residual, manual)
    for i in range(n):
        if used[i]:
            status[i] = "used"
        elif cand[i] and manual[i]:
            status[i] = "excluded (manual)"
        elif auto[i]:
            status[i] = "outlier (auto)"
    return CoregResult(t, pts, status, vx, vy)


def robust_fit(x1, y1, x2, y2, candidate: np.ndarray, model: str, k_sigma: float = 3.0,
               max_residual: float = 0.0, manual_exclude: np.ndarray | None = None,
               max_iter: int = 20):
    """Fit with iterative rejection of points whose residual exceeds
    ``k_sigma`` x RMS (0 = off) or ``max_residual`` (map units, 0 = off).

    Returns (transform, vx, vy, used_mask, auto_rejected_mask).
    """
    cand = np.asarray(candidate, bool).copy()
    if manual_exclude is not None:
        cand &= ~np.asarray(manual_exclude, bool)
    use = cand.copy()
    for _ in range(max_iter):
        if use.sum() < MIN_POINTS[model]:
            raise ValueError(f"Only {int(use.sum())} usable stable points; the {model} model "
                             f"needs at least {MIN_POINTS[model]}.")
        t, _, _ = fit_transform(x1[use], y1[use], x2[use], y2[use], model)
        px, py = t.apply(x1, y1)
        vx, vy = x2 - px, y2 - py
        r = np.hypot(vx, vy)
        rms = math.sqrt(float(np.mean(r[use] ** 2))) if use.any() else 0.0
        keep = cand & np.isfinite(r)
        if k_sigma > 0 and use.sum() > N_PARAMS[model] // 2 + 1:
            keep &= r <= max(k_sigma * rms, 1e-12)
        if max_residual > 0:
            keep &= r <= max_residual
        if np.array_equal(keep, use):
            break
        if keep.sum() < MIN_POINTS[model]:
            break
        use = keep
    t, _, _ = fit_transform(x1[use], y1[use], x2[use], y2[use], model)
    px, py = t.apply(x1, y1)
    return t, x2 - px, y2 - py, use, cand & ~use


# ------------------------------------------------------------------ input
_SPLIT = re.compile(r"[\s,;]+")


def read_xy_file(path: str) -> np.ndarray:
    """Read X Y coordinates from a text file (first two columns; other columns
    and lines that do not start with two numbers, e.g. a header, are ignored)."""
    pts = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = [p for p in _SPLIT.split(line.strip()) if p]
            if len(parts) < 2:
                continue
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    if not pts:
        raise ValueError(f"No X Y coordinates found in {path}")
    return np.asarray(pts, float)
