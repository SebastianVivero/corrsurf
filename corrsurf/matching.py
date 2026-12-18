"""
Area-based image matching for one point.

Three correlators are available:

* ``NCC`` - normalized cross-correlation in image space. A reference block
  from image 1 is moved over a larger search window in image 2. This is the
  classic method described by Kaab & Vollmer (2000).
* ``OC``  - orientation correlation (Fitch et al., 2002; Heid & Kaab, 2012).
  Both images are turned into unit gradient-direction images
  ``sgn(dI/dx + i dI/dy)`` and these are cross-correlated (computed with FFTs).
  It is far less sensitive to illumination, shadow and contrast changes.
* ``PC``  - phase correlation (Kuglin & Hines, 1975). Two equally sized,
  apodized windows are compared through their normalized cross-power
  spectrum. It uses one window size (the search window); the largest
  displacement it can find is half of that window.

Conventions
-----------
Arrays are indexed ``[row, col]``. A chip of size ``n`` centred on pixel
``(r, c)`` covers rows ``r - n//2 ... r - n//2 + n - 1``. Displacements are
returned in pixels as ``dx`` (columns, positive to the right) and ``dy``
(rows, positive downwards) and describe where the feature at ``(r, c)`` in
image 1 is found in image 2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IMPORT_PROBLEMS: dict = {}  # optional module -> why it is installed but could not be loaded


class quiet_errors:
    """Silence error reports while importing compiled modules.

    A compiled module built for another NumPy version reports its failure
    through ``sys.excepthook`` (shown by QGIS as a Python error dialog) and
    writes to ``sys.stderr`` (``None`` in QGIS on Windows, which turns the
    clean ImportError into an AttributeError). Both are redirected here; the
    import then simply fails and the caller falls back.
    """

    def __enter__(self):
        import io
        import sys

        self.hook, self.err = sys.excepthook, sys.stderr
        self.text = io.StringIO()
        sys.excepthook, sys.stderr = (lambda *a: None), self.text
        return self

    def __exit__(self, *exc):
        import sys

        sys.excepthook, sys.stderr = self.hook, self.err
        return False


def describe_import_error(exc: BaseException, report: str = "") -> str:
    """Short reason why an installed module could not be imported."""
    text = f"{exc}\n{report}"
    if "NumPy 1.x" in text or "_ARRAY_API" in text or "numpy.core.multiarray failed" in text:
        return (f"it was built for NumPy 1.x, but NumPy {np.__version__} is installed "
                "(NumPy was probably upgraded by pip)")
    first = next((ln.strip() for ln in str(exc).splitlines() if ln.strip()), "")
    return f"{type(exc).__name__}: {first}" if first else type(exc).__name__


def quiet_import(name: str):
    """Import an optional module; None if it is missing or broken (reason in IMPORT_PROBLEMS)."""
    import importlib

    top = name.split(".")[0]
    if top in IMPORT_PROBLEMS or name in IMPORT_PROBLEMS:
        return None
    q = quiet_errors()
    try:
        with q:
            return importlib.import_module(name)
    except Exception as exc:  # missing, built for another NumPy, DLL problems ...
        if not (isinstance(exc, ModuleNotFoundError) and exc.name == top):  # installed, but broken
            IMPORT_PROBLEMS[name] = describe_import_error(exc, q.text.getvalue())
        return None


# SciPy is optional (faster FFTs); NumPy fallbacks are used without it.
sfft = quiet_import("scipy.fft")
_signal = quiet_import("scipy.signal") if sfft is not None else None
HAS_SCIPY = sfft is not None and _signal is not None
_scipy_fftconvolve = _signal.fftconvolve if HAS_SCIPY else None
if not HAS_SCIPY:
    sfft = np.fft

# OpenCV is optional; it only makes NCC faster.
cv2 = quiet_import("cv2")
_HAS_CV2 = cv2 is not None


def _fast_len(n: int) -> int:
    """Smallest 2**a * 3**b * 5**c >= n (efficient FFT size)."""
    best = 1 << max(0, (n - 1).bit_length())
    f5 = 1
    while f5 < best:
        f35 = f5
        while f35 < best:
            f = f35
            while f < n:
                f *= 2
            best = min(best, f)
            f35 *= 3
        f5 *= 5
    return best


def fftconvolve(a: np.ndarray, k: np.ndarray, mode: str = "valid") -> np.ndarray:
    """2-D linear convolution, 'valid' part (SciPy if available, else NumPy)."""
    if mode != "valid":
        raise ValueError("only mode='valid' is implemented")
    if HAS_SCIPY:
        return _scipy_fftconvolve(a, k, mode="valid")
    shape = (_fast_len(a.shape[0] + k.shape[0] - 1), _fast_len(a.shape[1] + k.shape[1] - 1))
    if np.iscomplexobj(a) or np.iscomplexobj(k):
        full = np.fft.ifft2(np.fft.fft2(a, shape) * np.fft.fft2(k, shape))
    else:
        full = np.fft.irfft2(np.fft.rfft2(a, shape) * np.fft.rfft2(k, shape), shape)
    return full[k.shape[0] - 1 : a.shape[0], k.shape[1] - 1 : a.shape[1]]


def maximum_filter3(c: np.ndarray) -> np.ndarray:
    """3 x 3 maximum filter with edge replication."""
    p = np.pad(c, 1, mode="edge")
    h, w = c.shape
    out = c.copy()
    for di in range(3):
        for dj in range(3):
            np.maximum(out, p[di : di + h, dj : dj + w], out=out)
    return out


METHODS = {
    "NCC": "Normalized cross-correlation",
    "OC": "Orientation correlation",
    "PC": "Phase correlation",
}
SUBPIXEL_METHODS = {
    "none": "None (integer pixels)",
    "parabolic": "Parabolic fit",
    "gaussian": "Gaussian fit",
    "quadratic2d": "2-D quadratic surface",
    "intensity": "Bi-cubic intensity interpolation",
}
# Methods that support intensity interpolation (phase correlation falls back to a Gaussian fit).
INTENSITY_METHODS = ("NCC", "OC")
DEFAULT_UPSAMPLE = 10  # 1/10 pixel, as in CIAS
REFINE_RADIUS = 1  # +/- original pixels searched around the pixel-level peak

# ----------------------------------------------------------------- flags
NOT_PROCESSED = -1  # grid point outside the area of interest
OK = 0
NODATA = 1  # window leaves the image or contains no-data pixels
NOTEXTURE = 2  # reference block has no contrast
EDGE = 3  # correlation peak on the border of the search window
LOWPEAK = 4  # peak correlation below threshold
LOWRATIO = 5  # peak ratio below threshold
TOOLARGE = 6  # displacement larger than allowed
OUTLIER = 7  # rejected by the neighbourhood (median) filter
BACKMATCH = 8  # back-matching (image 2 -> image 1) does not return to the start
TOOSMALL = 9  # displacement smaller than the minimum (e.g. stable ground, noise level)
AZIMUTH = 10  # direction of movement outside the azimuth range

FLAG_NAMES = {
    NOT_PROCESSED: "outside AOI",
    OK: "valid",
    NODATA: "no data / image border",
    NOTEXTURE: "no texture",
    EDGE: "peak on search border",
    LOWPEAK: "low correlation",
    LOWRATIO: "low peak ratio",
    TOOLARGE: "displacement too large",
    OUTLIER: "neighbourhood outlier",
    BACKMATCH: "back-matching mismatch",
    TOOSMALL: "displacement too small",
    AZIMUTH: "azimuth outside range",
}

PEAK_RATIO_CAP = 99.0


@dataclass
class MatchResult:
    """Outcome of matching one point."""

    dx: float = np.nan
    dy: float = np.nan
    peak: float = np.nan
    peak_ratio: float = np.nan
    flag: int = OK
    # Only filled when ``keep_surface=True`` (used by the point inspector).
    surface: np.ndarray | None = field(default=None, repr=False)
    peak_index: tuple[int, int] | None = None
    zero_index: tuple[int, int] | None = None


# ------------------------------------------------------------ geometry
def chip_sizes(method: str, block: int, search: int) -> tuple[int, int]:
    """Reference and search chip sizes used by ``method``."""
    if method == "PC":
        return search, search
    return block, search


def required_margin(method: str, block: int, search: int) -> int:
    """Pixels needed around a grid point so all chips fit."""
    return max(chip_sizes(method, block, search)) // 2 + 4  # +4: room for interpolation


def validate_sizes(method: str, block: int, search: int) -> None:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if method == "PC":
        if search < 8:
            raise ValueError("Phase correlation needs a window of at least 8 px.")
        return
    if block < 3:
        raise ValueError("Reference block must be at least 3 px.")
    if search <= block:
        raise ValueError("Search window must be larger than the reference block.")


def extract(img: np.ndarray, r: int, c: int, size: int) -> np.ndarray | None:
    """Square chip of ``size`` centred on (r, c); None if it leaves ``img``."""
    h = size // 2
    r0, c0 = r - h, c - h
    if r0 < 0 or c0 < 0 or r0 + size > img.shape[0] or c0 + size > img.shape[1]:
        return None
    return img[r0 : r0 + size, c0 : c0 + size]


# ------------------------------------------------------- preprocessing
def orientation_image(a: np.ndarray) -> np.ndarray:
    """Unit gradient-direction image sgn(gx + i*gy) used by OC (complex64).

    NaN pixels (no data) stay NaN so windows touching them can be rejected.
    """
    a = np.asarray(a, dtype=np.float32)
    gy, gx = np.gradient(a)
    z = (gx + 1j * gy).astype(np.complex64)
    mag = np.abs(z)
    finite = np.isfinite(mag)
    if not finite.any():
        return z
    tiny = 1e-6 * float(np.nanmax(mag)) if np.nanmax(mag) > 0 else 0.0
    out = np.zeros_like(z)
    good = finite & (mag > tiny)
    out[good] = z[good] / mag[good]
    out[~finite] = np.nan + 1j * np.nan
    return out


def prepare(img: np.ndarray, method: str) -> np.ndarray:
    """Convert an image window into what the correlator works on."""
    if method == "OC":
        return orientation_image(img)
    return np.asarray(img, dtype=np.float32)


# ------------------------------------------------------------ surfaces
def _standardize(a: np.ndarray) -> np.ndarray | None:
    a = np.asarray(a, dtype=np.float64)
    s = a.std()
    if not np.isfinite(s) or s < 1e-9 * max(1.0, abs(a.mean())):
        return None
    return (a - a.mean()) / s


def _ncc_fft(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """NCC surface ('valid' part) with FFTs and integral images."""
    nr, nc = t.shape
    n = t.size
    t0 = t - t.mean()
    num = fftconvolve(s, t0[::-1, ::-1], mode="valid")
    ii = np.pad(s, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ii2 = np.pad(s * s, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def box(i):
        return i[nr:, nc:] - i[:-nr, nc:] - i[nr:, :-nc] + i[:-nr, :-nc]

    ssum, ssq = box(ii), box(ii2)
    var = ssq - ssum * ssum / n
    den = np.sqrt(np.maximum(var, 0.0)) * np.sqrt((t0 * t0).sum())
    flat = var <= 1e-8 * n
    out = np.zeros_like(num)
    np.divide(num, den, out=out, where=~flat)
    return out


def ncc_surface(ref: np.ndarray, search: np.ndarray, use_cv2: bool = True):
    if use_cv2 and _HAS_CV2:
        # TM_CCOEFF_NORMED is invariant to brightness and contrast; centring the
        # chips is enough to keep float32 precise for large digital numbers.
        t = np.asarray(ref, dtype=np.float32)
        m = float(t.mean())
        t = t - np.float32(m)
        sd = float(np.sqrt(np.mean(t * t)))
        if not np.isfinite(sd) or sd < 1e-9 * max(1.0, abs(m)):
            return None
        srch = np.asarray(search, dtype=np.float32)
        srch = srch - np.float32(srch.mean())
        c = cv2.matchTemplate(srch, t, cv2.TM_CCOEFF_NORMED).astype(np.float64)
        if not np.isfinite(c).all():  # flat search areas
            c[~np.isfinite(c)] = 0.0
        return np.clip(c, -1.0, 1.0, out=c)
    t = _standardize(ref)
    if t is None:
        return None
    s = _standardize(search)
    if s is None:
        return np.zeros((search.shape[0] - ref.shape[0] + 1,
                         search.shape[1] - ref.shape[1] + 1))
    c = _ncc_fft(t, s)
    c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(c, -1.0, 1.0)


def oc_surface(ref: np.ndarray, search: np.ndarray):
    """Orientation correlation of complex orientation chips ('valid' part).

    The value at the peak is the mean cosine of the gradient-direction
    difference over the reference block, so it lies in [-1, 1].
    """
    n_valid = np.count_nonzero(ref)
    if n_valid < 0.1 * ref.size:
        return None
    if _HAS_CV2:  # Re(sum S conj(T)) = sum(Sr Tr + Si Ti): two real correlations
        sr, si = (np.ascontiguousarray(search.real, np.float32),
                  np.ascontiguousarray(search.imag, np.float32))
        tr, ti = (np.ascontiguousarray(ref.real, np.float32),
                  np.ascontiguousarray(ref.imag, np.float32))
        c = (cv2.matchTemplate(sr, tr, cv2.TM_CCORR).astype(np.float64)
             + cv2.matchTemplate(si, ti, cv2.TM_CCORR))
        return c / n_valid
    k = np.conj(ref)[::-1, ::-1]
    c = fftconvolve(search.astype(np.complex128), k.astype(np.complex128), mode="valid")
    return c.real / n_valid


PC_SPECTRAL_SIGMA = 0.15  # cycles/pixel, Gaussian weight on the cross-power spectrum
_PC_CACHE: dict = {}


def _pc_weights(shape):
    w = _PC_CACHE.get(shape)
    if w is None:
        han = np.outer(np.hanning(shape[0]), np.hanning(shape[1]))
        ky = sfft.fftfreq(shape[0])[:, None]
        kx = sfft.fftfreq(shape[1])[None, :]
        spec = np.exp(-(kx**2 + ky**2) / (2 * PC_SPECTRAL_SIGMA**2))
        w = _PC_CACHE[shape] = (han, spec / spec.mean())
    return w


def pc_surface(ref: np.ndarray, search: np.ndarray):
    """Phase correlation surface (fft-shifted, zero lag at index n//2).

    Both windows are apodized with a Hann window. The normalized cross-power
    spectrum is weighted with a Gaussian (sigma = 0.15 cycles/px) which
    suppresses noisy high frequencies and gives a smooth, Gaussian-shaped
    peak that sub-pixel fitting handles well. A perfect match gives 1.
    """
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(search, dtype=np.float64)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return None
    han, spec = _pc_weights(a.shape)
    fa = sfft.fft2((a - a.mean()) * han)
    fb = sfft.fft2((b - b.mean()) * han)
    cross = np.conj(fa) * fb
    cross /= np.abs(cross) + 1e-12
    r = sfft.ifft2(cross * spec).real
    return sfft.fftshift(r)


# ------------------------------------------------------------ sub-pixel
_Q2D_PINV = None


def _q2d_pinv():
    global _Q2D_PINV
    if _Q2D_PINV is None:
        yy, xx = np.mgrid[-1:2, -1:2]
        x, y = xx.ravel().astype(float), yy.ravel().astype(float)
        design = np.column_stack([np.ones(9), x, y, x * x, x * y, y * y])
        _Q2D_PINV = np.linalg.pinv(design)
    return _Q2D_PINV


def _fit1d(cm: float, c0: float, cp: float, gaussian: bool) -> float:
    if gaussian and cm > 0 and c0 > 0 and cp > 0:
        lm, l0, lp = np.log(cm), np.log(c0), np.log(cp)
        den = lm - 2 * l0 + lp
        if den < 0:
            return 0.5 * (lm - lp) / den
    den = cm - 2 * c0 + cp
    if den < 0:
        return 0.5 * (cm - cp) / den
    return 0.0


def subpixel_offset(c: np.ndarray, i: int, j: int, mode: str) -> tuple[float, float]:
    """Sub-pixel (row, col) offset of the peak at integer index (i, j)."""
    if mode == "none":
        return 0.0, 0.0
    h, w = c.shape
    if i <= 0 or j <= 0 or i >= h - 1 or j >= w - 1:
        return 0.0, 0.0
    if mode == "quadratic2d":
        coef = _q2d_pinv() @ c[i - 1 : i + 2, j - 1 : j + 2].ravel()
        _, b, cy, d, e, f = coef
        hess = np.array([[2 * d, e], [e, 2 * f]])
        det = np.linalg.det(hess)
        if det > 0 and hess[0, 0] < 0:
            ox, oy = np.linalg.solve(hess, [-b, -cy])
            if abs(ox) <= 1 and abs(oy) <= 1:
                return float(oy), float(ox)
        mode = "parabolic"  # fall back
    gaussian = mode == "gaussian"
    oy = _fit1d(c[i - 1, j], c[i, j], c[i + 1, j], gaussian)
    ox = _fit1d(c[i, j - 1], c[i, j], c[i, j + 1], gaussian)
    return float(np.clip(oy, -1, 1)), float(np.clip(ox, -1, 1))


def peak_ratio(c: np.ndarray, i: int, j: int, exclusion: int = 2) -> float:
    """Highest peak divided by the second-highest local maximum.

    Local maxima within ``exclusion`` px of the main peak are ignored.
    Returns ``PEAK_RATIO_CAP`` if there is no positive secondary peak.
    """
    p1 = c[i, j]
    h, w = c.shape
    p = np.full((h + 2, w + 2), -np.inf)
    p[1:-1, 1:-1] = c
    is_max = c >= p[0:h, 0:w]  # local maxima: >= all 8 neighbours
    for di, dj in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        is_max &= c >= p[di:di + h, dj:dj + w]
    is_max[max(0, i - exclusion):i + exclusion + 1, max(0, j - exclusion):j + exclusion + 1] = False
    if not is_max.any():
        return PEAK_RATIO_CAP
    p2 = c[is_max].max()
    if p2 <= 1e-9 or p1 <= 0:
        return PEAK_RATIO_CAP if p1 > 0 else 0.0
    return float(min(p1 / p2, PEAK_RATIO_CAP))


# ------------------------------------------------------------- matching
# ------------------------------------------- bi-cubic intensity interpolation
def keys_kernel(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Cubic convolution kernel of Keys (1981), as used by MATLAB's imresize."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    out = np.zeros_like(x)
    m1 = x <= 1
    m2 = (x > 1) & (x < 2)
    out[m1] = (a + 2) * x[m1] ** 3 - (a + 3) * x[m1] ** 2 + 1
    out[m2] = a * x[m2] ** 3 - 5 * a * x[m2] ** 2 + 8 * a * x[m2] - 4 * a
    return out


_UPS_CACHE: dict = {}


def _upsample_matrix(lo: int, hi: int, k: int, margin: int = 2) -> np.ndarray:
    """Matrix W so that W @ v resamples a 1-D profile of ``lo + hi + 1 + 2*margin``
    pixels (centre pixel at index ``lo + margin``) at the positions
    ``centre + m / k`` for ``m = -lo*k ... hi*k`` with bi-cubic convolution."""
    key = (lo, hi, k, margin)
    w = _UPS_CACHE.get(key)
    if w is None:
        n_in = lo + hi + 1 + 2 * margin
        pos = lo + margin + np.arange(-lo * k, hi * k + 1) / k
        w = np.zeros((pos.size, n_in))
        base = np.floor(pos).astype(int)
        rows = np.arange(pos.size)
        for o in (-1, 0, 1, 2):
            idx = base + o
            ok = (idx >= 0) & (idx < n_in)
            w[rows[ok], idx[ok]] += keys_kernel(pos[ok] - idx[ok])
        w = _UPS_CACHE[key] = w
    return w


def upsampled_chip(img: np.ndarray, r: int, c: int, lo: int, hi: int, k: int,
                   margin: int = 2) -> np.ndarray | None:
    """Chip covering pixels r-lo..r+hi (and c-lo..c+hi), resampled to 1/k pixel."""
    r0, c0 = r - lo - margin, c - lo - margin
    n = lo + hi + 1 + 2 * margin
    if r0 < 0 or c0 < 0 or r0 + n > img.shape[0] or c0 + n > img.shape[1]:
        return None
    chip = np.asarray(img[r0:r0 + n, c0:c0 + n], dtype=np.float64)
    if np.isnan(chip).any():
        return None
    w = _upsample_matrix(lo, hi, k, margin)
    return w @ chip @ w.T


def refine_by_intensity_interpolation(raw1, raw2, r, c, r2, c2, block, method="NCC",
                                      k=DEFAULT_UPSAMPLE, radius=REFINE_RADIUS):
    """Sub-pixel refinement by bi-cubic intensity interpolation (Debella-Gilo & Kaab, 2011).

    The reference block (centred on (r, c) of image 1) and a search area of
    +/- ``radius`` pixels around the pixel-level match (r2, c2) in image 2 are
    resampled to 1/k pixel with bi-cubic convolution and correlated again.
    Returns the (dy, dx) offset of the best fine position from (r2, c2), in
    original pixels, or None if the refinement is not possible.
    """
    lo, hi = block // 2, block - 1 - block // 2
    t = upsampled_chip(raw1, r, c, lo, hi, k)
    s = upsampled_chip(raw2, r2, c2, lo + radius, hi + radius, k)
    if t is None or s is None:
        return None
    if method == "OC":
        surf = oc_surface(orientation_image(t), orientation_image(s))
    else:
        surf = ncc_surface(t, s)
    if surf is None:
        return None
    i, j = np.unravel_index(int(np.argmax(surf)), surf.shape)
    if i == 0 or j == 0 or i == surf.shape[0] - 1 or j == surf.shape[1] - 1:
        return None  # pixel-level peak was not the true peak; keep the fallback
    z = radius * k
    return (i - z) / k, (j - z) / k


def match_point(
    prep1: np.ndarray,
    prep2: np.ndarray,
    r: int,
    c: int,
    method: str = "NCC",
    block: int = 31,
    search: int = 81,
    subpixel: str = "gaussian",
    keep_surface: bool = False,
    search_center: tuple[int, int] | None = None,
    raw1: np.ndarray | None = None,
    raw2: np.ndarray | None = None,
    upsample: int = DEFAULT_UPSAMPLE,
) -> MatchResult:
    """Match the feature centred on (r, c) of ``prep1`` inside ``prep2``.

    ``prep1``/``prep2`` are outputs of :func:`prepare` on the same pixel grid.
    The search window is centred on ``search_center`` (row, col) in ``prep2``
    (default: the same pixel); ``dx``/``dy`` are relative to that centre.

    With ``subpixel="intensity"`` the pixel-level match is refined by bi-cubic
    interpolation of the image intensities (``raw1``/``raw2``, the images
    before :func:`prepare`; needed for OC) to 1/``upsample`` pixel. Peak and
    peak ratio stay those of the pixel-level correlation, so thresholds do not
    depend on the sub-pixel method.
    """
    ref_size, search_size = chip_sizes(method, block, search)
    r2, c2 = (r, c) if search_center is None else search_center
    ref = extract(prep1, r, c, ref_size)
    srch = extract(prep2, r2, c2, search_size)
    if ref is None or srch is None:
        return MatchResult(flag=NODATA)
    if np.isnan(ref.sum()) or np.isnan(srch.sum()):  # NaN propagates through the sum
        return MatchResult(flag=NODATA)

    if method == "NCC":
        surf = ncc_surface(ref, srch)
        zero = (search_size // 2 - ref_size // 2,) * 2
    elif method == "OC":
        surf = oc_surface(ref, srch)
        zero = (search_size // 2 - ref_size // 2,) * 2
    elif method == "PC":
        surf = pc_surface(ref, srch)
        zero = (search_size // 2,) * 2
    else:
        raise ValueError(f"Unknown method {method!r}")
    if surf is None:
        return MatchResult(flag=NOTEXTURE)

    i, j = np.unravel_index(int(np.argmax(surf)), surf.shape)
    pk = float(surf[i, j])
    pr = peak_ratio(surf, i, j)
    h, w = surf.shape
    on_edge = i == 0 or j == 0 or i == h - 1 or j == w - 1
    oy = ox = 0.0
    if not on_edge:
        if subpixel == "intensity":
            fine = None
            if method in INTENSITY_METHODS and upsample > 1:
                a = raw1 if raw1 is not None else (prep1 if method == "NCC" else None)
                b = raw2 if raw2 is not None else (prep2 if method == "NCC" else None)
                if a is not None and b is not None:
                    fine = refine_by_intensity_interpolation(
                        a, b, r, c, r2 + int(i) - zero[0], c2 + int(j) - zero[1],
                        ref_size, method, int(upsample))
            oy, ox = fine if fine is not None else subpixel_offset(surf, i, j, "gaussian")
        else:
            oy, ox = subpixel_offset(surf, i, j, subpixel)
    res = MatchResult(
        dx=float(j + ox - zero[1]),
        dy=float(i + oy - zero[0]),
        peak=pk,
        peak_ratio=pr,
        flag=EDGE if on_edge else OK,
    )
    if keep_surface:
        res.surface = surf
        res.peak_index = (int(i), int(j))
        res.zero_index = zero
    return res
