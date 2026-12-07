"""
Batched matching on an NVIDIA GPU with CuPy.

All points of a tile are matched at once: the reference blocks and search
windows are cut out on the GPU, the correlation surfaces of all points are
computed with batched FFTs, and peak, peak ratio, sub-pixel position
(including bi-cubic intensity interpolation) and back-matching are evaluated
for all points together. The code is written against the NumPy API (``xp``),
so it runs unchanged with NumPy for testing; results match the CPU path
(:func:`corrsurf.tiles.match_tile`) up to floating-point rounding.

Install CuPy into the Python that runs CorrSurf, e.g. in the OSGeo4W Shell
of QGIS on Windows (see :func:`install_hint` for the right command)::

    python -m pip install "cupy-cuda12x[ctk]" "numpy==2.x.y"     # NumPy 2.x (CuPy 14)
    python -m pip install "cupy-cuda12x<14" "nvidia-cuda-nvrtc-cu12==12.6.*" ^
        "nvidia-cuda-runtime-cu12==12.6.*" "nvidia-cufft-cu12" "nvidia-cublas-cu12" ^
        "numpy==1.26.4"                                          # NumPy 1.x (QGIS 3.40)

The first GPU run compiles CUDA kernels (CuPy caches them on disk), so it
takes longer than later runs.
"""
from __future__ import annotations

import glob
import math
import os
import sys
import time

import numpy as np

from . import matching as M

_CP = None
_CP_ERR = None
MEMORY_BUDGET = 512e6  # bytes of FFT work arrays per batch
POINT_BUDGET = 1.5e9  # bytes of chips and correlation surfaces per batch of points


# ------------------------------------------------- CUDA libraries (Windows)
NVRTC12 = "nvrtc64_120_0.dll"  # the CUDA 12 runtime compiler that CuPy 13 (cupy-cuda12x) loads
CUDA12_PIP = ('"nvidia-cuda-nvrtc-cu12==12.6.*" "nvidia-cuda-runtime-cu12==12.6.*" '
              '"nvidia-cufft-cu12" "nvidia-cublas-cu12"')
_IS_WINDOWS = os.name == "nt"
_DLL_HANDLES = []  # os.add_dll_directory handles (kept open)
CUDA_NOTES: list = []  # what was found and set up (shown in the log)


def find_cuda12(sys_path=None, environ=None, program_files=None):
    """CUDA 12 library folders: ``(pip_dirs, toolkit_roots, pip_runtime)``.

    ``pip_dirs``: DLL folders of NVIDIA pip packages (``site-packages/nvidia/*/bin``);
    ``toolkit_roots``: installed CUDA Toolkits whose ``bin`` holds the CUDA 12 NVRTC
    (from ``CUDA_PATH``, ``CUDA_PATH_V12_x`` and the default install folder);
    ``pip_runtime``: the ``nvidia/cuda_runtime`` package folder (headers), or None.
    """
    sys_path = sys.path if sys_path is None else sys_path
    environ = os.environ if environ is None else environ
    program_files = program_files or environ.get("ProgramFiles", r"C:\Program Files")
    pip_dirs, pip_runtime = [], None
    for p in sys_path:
        for d in sorted(glob.glob(os.path.join(p, "nvidia", "*", "bin"))):
            if glob.glob(os.path.join(d, "*.dll")):
                pip_dirs.append(d)
        rt = os.path.join(p, "nvidia", "cuda_runtime")
        if pip_runtime is None and os.path.isdir(os.path.join(rt, "include")):
            pip_runtime = rt
    roots = [v for k, v in sorted(environ.items()) if k.upper() == "CUDA_PATH"]
    roots += [v for k, v in sorted(environ.items(), reverse=True)
              if k.upper().startswith("CUDA_PATH_V12")]
    roots += sorted(glob.glob(os.path.join(program_files, "NVIDIA GPU Computing Toolkit", "CUDA",
                                           "v12.*")), reverse=True)
    toolkits, seen = [], set()
    for r in roots:
        key = os.path.normcase(os.path.abspath(r)) if r else ""
        if r and key not in seen and os.path.isfile(os.path.join(r, "bin", NVRTC12)):
            toolkits.append(r)
        seen.add(key)
    return list(dict.fromkeys(pip_dirs)), toolkits, pip_runtime


def _prepare_windows_cuda():
    """Before CuPy 13 is imported on Windows: make the CUDA 12 libraries findable.

    CuPy 13 looks for them in ``CUDA_PATH``. That fails when ``CUDA_PATH`` points
    to CUDA 13 (installed next to 12), or when the libraries come from NVIDIA's
    pip packages. Only this process is changed.
    """
    if not _IS_WINDOWS or CUDA_NOTES:
        return
    pip_dirs, toolkits, pip_runtime = find_cuda12()
    cur = os.environ.get("CUDA_PATH", "")
    CUDA_NOTES.append(f"CUDA_PATH = {cur or '(not set)'}")
    cur_ok = bool(cur) and os.path.isfile(os.path.join(cur, "bin", NVRTC12))
    if not cur_ok and toolkits:
        os.environ["CUDA_PATH"] = toolkits[0]
        CUDA_NOTES.append(f"using the CUDA 12 Toolkit in {toolkits[0]}")
    elif not cur_ok and pip_runtime is not None:
        os.environ["CUDA_PATH"] = pip_runtime  # headers (include) and cudart (bin)
        CUDA_NOTES.append(f"using CUDA 12 from pip packages in {os.path.dirname(pip_runtime)}")
    dirs = list(pip_dirs)
    if os.path.isfile(os.path.join(os.environ.get("CUDA_PATH", ""), "bin", NVRTC12)):
        dirs.insert(0, os.path.join(os.environ["CUDA_PATH"], "bin"))
    for d in dirs:
        try:
            _DLL_HANDLES.append(os.add_dll_directory(d))
        except (OSError, AttributeError):
            pass
    if dirs:  # also for libraries that the CUDA DLLs load themselves
        os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])
        CUDA_NOTES.append("DLL folders: " + "; ".join(dirs))
    else:
        CUDA_NOTES.append(f"no CUDA 12 libraries ({NVRTC12}) found")


def cuda_hint(error: str) -> str:
    """Advice for a CUDA library problem (empty if the error is something else)."""
    if not any(t in error for t in ("nvrtc", ".dll", "CUDA path", "cuda_fp16", "vector_types")):
        return ""
    return ("CuPy 13 (cupy-cuda12x) needs the CUDA 12 libraries; CUDA 13 doesn't work with it. "
            "Close QGIS, open the OSGeo4W Shell as administrator and run:  python -m pip install "
            f'{CUDA12_PIP} "numpy=={np.__version__}"  then start QGIS again. (Or install a CUDA '
            "Toolkit 12.x from developer.nvidia.com/cuda-toolkit-archive; it can stay next to "
            "CUDA 13.)")


# ---------------------------------------------------------------- device
def reset():
    """Forget a failed GPU check so the next one tries again."""
    global _CP_ERR
    if _CP is None:
        _CP_ERR = None
        CUDA_NOTES.clear()


def _cupy():
    global _CP, _CP_ERR
    if _CP is None and _CP_ERR is None:
        _prepare_windows_cuda()
        q = M.quiet_errors()
        try:
            with q:  # a CuPy that doesn't fit this NumPy must not raise an error dialog
                import cupy as cp
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("no CUDA device found")
            x = cp.arange(64, dtype=cp.float32).reshape(8, 8)  # initialise the device and
            float(cp.fft.irfft2(cp.fft.rfft2(x), s=x.shape).sum())  # check NVRTC and cuFFT
            _CP = cp
        except Exception as exc:  # not installed, broken install, driver or CUDA problems
            if isinstance(exc, ModuleNotFoundError) and exc.name == "cupy":
                _CP_ERR = "CuPy is not installed"
            elif isinstance(exc, ImportError):
                _CP_ERR = "CuPy is installed but can't be loaded: " + M.describe_import_error(
                    exc, q.text.getvalue())
            else:
                _CP_ERR = f"{type(exc).__name__}: {exc}".strip()
    return _CP


def installed() -> bool:
    """True if CuPy can be found (cheap: does not import it or touch the GPU)."""
    import importlib.util

    try:
        return importlib.util.find_spec("cupy") is not None
    except (ImportError, ValueError):
        return False


def install_command() -> str:
    """pip command that installs a CuPy matching this Python without touching its NumPy.

    QGIS 3.x ships NumPy 1.26 and its GDAL is built for NumPy 1.x: letting pip
    upgrade NumPy (CuPy 14 needs NumPy 2) breaks QGIS. The NumPy pin prevents that.
    With NumPy 1.x, CuPy 13 is installed together with NVIDIA's CUDA 12 pip
    packages, which :func:`_prepare_windows_cuda` makes findable (no CUDA Toolkit needed).
    """
    pin = f'"numpy=={np.__version__}"'
    if int(np.__version__.split(".")[0]) >= 2:
        return f'python -m pip install "cupy-cuda12x[ctk]" {pin}'
    return f'python -m pip install "cupy-cuda12x<14" {CUDA12_PIP} {pin}'


def install_hint() -> str:
    """How to install CuPy into this Python (shown in the GUI)."""
    return ("Close QGIS, open the OSGeo4W Shell as administrator and run:  "
            f"{install_command()}  then start QGIS again. The numpy part keeps pip from replacing "
            "the NumPy of QGIS, which would break GDAL.")


def available() -> tuple[bool, str]:
    """(True, "") if a CUDA GPU can be used, else (False, reason)."""
    return _cupy() is not None, _CP_ERR or ""


def device_name() -> str:
    cp = _cupy()
    if cp is None:
        return "no GPU"
    try:
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        name = props.get("name", b"CUDA device")
        name = name.decode() if isinstance(name, bytes) else str(name)
        mem = props.get("totalGlobalMem", 0) / 2**30
    except Exception:
        return "CUDA device"
    return f"{name} ({mem:.0f} GB)" if mem else name


def release_memory():
    cp = _CP
    if cp is not None:
        try:
            cp.fft.config.get_plan_cache().clear()  # FFT plans hold work buffers
        except Exception:
            pass
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def match_tile(**payload) -> dict:
    """GPU version of :func:`corrsurf.tiles.match_tile` (same arguments and result)."""
    cp = _cupy()
    if cp is None:
        raise RuntimeError(f"GPU not available: {_CP_ERR}")
    return match_tile_batched(cp, dtype=np.float32, **payload)


# ------------------------------------------------------------- helpers
def _host(x):
    return x.get() if hasattr(x, "get") and not isinstance(x, np.ndarray) else np.asarray(x)


def _gather(xp, img, r0, c0, size):
    """(N, size, size) chips with top-left corners (r0, c0); and an 'inside' mask."""
    H, W = img.shape
    if H < size or W < size:
        n = r0.shape[0]
        return xp.full((n, size, size), xp.nan, dtype=img.dtype), xp.zeros(n, bool)
    inside = (r0 >= 0) & (c0 >= 0) & (r0 + size <= H) & (c0 + size <= W)
    r0c, c0c = xp.clip(r0, 0, H - size), xp.clip(c0, 0, W - size)
    ar = xp.arange(size)
    return img[r0c[:, None, None] + ar[None, :, None], c0c[:, None, None] + ar[None, None, :]], inside


def _finite_chips(xp, chips):
    return xp.isfinite(chips.sum(axis=(1, 2)))


def _box(xp, s, n):
    """Sums of all n x n windows of each search chip ('valid' part)."""
    p = xp.zeros((s.shape[0], s.shape[1] + 1, s.shape[2] + 1), dtype=xp.float64)
    p[:, 1:, 1:] = s
    ii = p.cumsum(axis=1).cumsum(axis=2)
    return ii[:, n:, n:] - ii[:, :-n, n:] - ii[:, n:, :-n] + ii[:, :-n, :-n]


def _chunks(nitems, per_item_bytes):
    step = max(1, int(MEMORY_BUDGET // max(per_item_bytes, 1)))
    return [slice(k, min(nitems, k + step)) for k in range(0, nitems, step)]


# ------------------------------------------------------------- surfaces
def _ncc(xp, ref, srch, dtype):
    """Batched NCC surfaces; returns (surfaces, no_texture_mask)."""
    N, n, _ = ref.shape
    m = srch.shape[1]
    ref = ref.astype(xp.float64)
    mean = ref.mean(axis=(1, 2))
    t = ref - mean[:, None, None]
    sd = xp.sqrt((t * t).mean(axis=(1, 2)))
    notex = ~(sd >= 1e-9 * xp.maximum(1.0, xp.abs(mean)))
    t = t / xp.where(sd > 0, sd, 1.0)[:, None, None]
    s = srch.astype(xp.float64)
    s = s - s.mean(axis=(1, 2))[:, None, None]
    ssd = xp.sqrt((s * s).mean(axis=(1, 2)))
    s = s / xp.where(ssd > 0, ssd, 1.0)[:, None, None]
    L = M._fast_len(m)  # circular correlation: the 'valid' part is exact for L >= m
    out = xp.empty((N, m - n + 1, m - n + 1), dtype=xp.float64)
    for sl in _chunks(N, L * L * 8 * 4):
        F = xp.fft.rfft2(s[sl].astype(dtype), s=(L, L)) * \
            xp.fft.rfft2(t[sl, ::-1, ::-1].astype(dtype), s=(L, L))
        num = xp.fft.irfft2(F, s=(L, L))[:, n - 1:m, n - 1:m].astype(xp.float64)
        ssum, ssq = _box(xp, s[sl], n), _box(xp, s[sl] * s[sl], n)
        var = ssq - ssum * ssum / (n * n)
        flat = var <= 1e-8 * n * n
        den = xp.sqrt(xp.maximum(var, 0.0)) * math.sqrt(n * n)
        c = num / xp.where(flat, 1.0, den)
        out[sl] = xp.clip(xp.where(flat, 0.0, c), -1.0, 1.0)
    return out, notex


def _orientation(xp, a):
    """Unit gradient-direction images of a stack (N, h, w) or one image (h, w)."""
    axes = (1, 2) if a.ndim == 3 else (0, 1)
    gy, gx = xp.gradient(a.astype(xp.float32), axis=axes)
    z = (gx + 1j * gy).astype(xp.complex64)
    mag = xp.abs(z)
    finite = xp.isfinite(mag)
    mmax = xp.max(xp.where(finite, mag, 0), axis=axes, keepdims=True)
    good = finite & (mag > 1e-6 * mmax) & (mmax > 0)
    out = xp.where(good, z / xp.where(good, mag, 1), 0).astype(xp.complex64)
    return xp.where(finite, out, xp.complex64(complex(np.nan, np.nan)))


def _oc(xp, ref, srch, dtype):
    N, n, _ = ref.shape
    m = srch.shape[1]
    nvalid = (ref != 0).sum(axis=(1, 2))
    notex = nvalid < 0.1 * n * n
    L = M._fast_len(m)  # circular correlation: the 'valid' part is exact for L >= m
    cdtype = xp.complex64 if dtype == np.float32 else xp.complex128
    out = xp.empty((N, m - n + 1, m - n + 1), dtype=xp.float64)
    k = xp.conj(ref)[:, ::-1, ::-1]
    for sl in _chunks(N, L * L * 16 * 3):
        F = xp.fft.fft2(srch[sl].astype(cdtype), s=(L, L)) * xp.fft.fft2(k[sl].astype(cdtype), s=(L, L))
        c = xp.fft.ifft2(F)[:, n - 1:m, n - 1:m].real.astype(xp.float64)
        out[sl] = c / xp.maximum(nvalid[sl], 1)[:, None, None]
    return out, notex


def _pc(xp, ref, srch, dtype):
    N, m, _ = ref.shape
    a = ref.astype(xp.float64)
    b = srch.astype(xp.float64)
    notex = (a.std(axis=(1, 2)) < 1e-9) | (b.std(axis=(1, 2)) < 1e-9)
    han, spec = M._pc_weights((m, m))
    han, spec = xp.asarray(han), xp.asarray(spec)
    out = xp.empty((N, m, m), dtype=xp.float64)
    cdtype = xp.complex64 if dtype == np.float32 else xp.complex128
    for sl in _chunks(N, m * m * 16 * 4):
        fa = xp.fft.fft2(((a[sl] - a[sl].mean(axis=(1, 2))[:, None, None]) * han).astype(dtype))
        fb = xp.fft.fft2(((b[sl] - b[sl].mean(axis=(1, 2))[:, None, None]) * han).astype(dtype))
        cross = xp.conj(fa) * fb
        cross = cross / (xp.abs(cross) + 1e-12)
        r = xp.fft.ifft2(cross * spec.astype(cdtype)).real.astype(xp.float64)
        out[sl] = xp.fft.fftshift(r, axes=(1, 2))
    return out, notex


# ------------------------------------------------- peak, ratio, sub-pixel
def _peaks(xp, C):
    N, h, w = C.shape
    flat = xp.where(xp.isfinite(C), C, -xp.inf).reshape(N, -1)
    idx = xp.argmax(flat, axis=1)
    i, j = idx // w, idx % w
    pk = xp.take_along_axis(flat, idx[:, None], axis=1)[:, 0]
    edge = (i == 0) | (j == 0) | (i == h - 1) | (j == w - 1)
    return i, j, pk, edge


def _peak_ratio(xp, C, i, j, pk, exclusion=2):
    N, h, w = C.shape
    P = xp.full((N, h + 2, w + 2), -xp.inf)
    P[:, 1:-1, 1:-1] = C
    is_max = C >= P[:, 0:h, 0:w]
    for di, dj in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        is_max &= C >= P[:, di:di + h, dj:dj + w]
    rows = xp.arange(h)[None, :, None]
    cols = xp.arange(w)[None, None, :]
    near = (xp.abs(rows - i[:, None, None]) <= exclusion) & (xp.abs(cols - j[:, None, None]) <= exclusion)
    p2 = xp.where(is_max & ~near, C, -xp.inf).reshape(N, -1).max(axis=1)
    cap = M.PEAK_RATIO_CAP
    ratio = xp.minimum(pk / xp.where(p2 > 1e-9, p2, 1.0), cap)
    ratio = xp.where((p2 <= 1e-9) | (pk <= 0), xp.where(pk > 0, cap, 0.0), ratio)
    return xp.where(xp.isfinite(p2), ratio, cap)


def _fit1d(xp, cm, c0, cp, gaussian):
    den = cm - 2 * c0 + cp
    para = xp.where(den < 0, 0.5 * (cm - cp) / xp.where(den < 0, den, -1.0), 0.0)
    if not gaussian:
        return para
    ok = (cm > 0) & (c0 > 0) & (cp > 0)
    lm, l0, lp = (xp.log(xp.where(ok, v, 1.0)) for v in (cm, c0, cp))
    gden = lm - 2 * l0 + lp
    use = ok & (gden < 0)
    g = 0.5 * (lm - lp) / xp.where(use, gden, -1.0)
    return xp.where(use, g, para)


def _subpixel(xp, C, i, j, mode):
    N, h, w = C.shape
    if mode == "none":
        return xp.zeros(N), xp.zeros(N)
    ic, jc = xp.clip(i, 1, h - 2), xp.clip(j, 1, w - 2)
    d = xp.arange(-1, 2)
    patch = C[xp.arange(N)[:, None, None], ic[:, None, None] + d[None, :, None],
              jc[:, None, None] + d[None, None, :]]
    gaussian = mode == "gaussian"
    oy = xp.clip(_fit1d(xp, patch[:, 0, 1], patch[:, 1, 1], patch[:, 2, 1], gaussian), -1, 1)
    ox = xp.clip(_fit1d(xp, patch[:, 1, 0], patch[:, 1, 1], patch[:, 1, 2], gaussian), -1, 1)
    if mode == "quadratic2d":
        pinv = xp.asarray(M._q2d_pinv())
        coef = patch.reshape(N, 9) @ pinv.T
        b, cy, dd, e, f = coef[:, 1], coef[:, 2], coef[:, 3], coef[:, 4], coef[:, 5]
        det = 4 * dd * f - e * e
        safe = xp.where(det != 0, det, 1.0)
        qx = (-2 * f * b + e * cy) / safe
        qy = (-2 * dd * cy + e * b) / safe
        use = (det > 0) & (2 * dd < 0) & (xp.abs(qx) <= 1) & (xp.abs(qy) <= 1)
        # the 1-D fall-back of the CPU path is parabolic, not Gaussian
        py = xp.clip(_fit1d(xp, patch[:, 0, 1], patch[:, 1, 1], patch[:, 2, 1], False), -1, 1)
        px = xp.clip(_fit1d(xp, patch[:, 1, 0], patch[:, 1, 1], patch[:, 1, 2], False), -1, 1)
        oy, ox = xp.where(use, qy, py), xp.where(use, qx, px)
    return oy, ox


# --------------------------------------------------- intensity interpolation
def _refine(xp, ra, rb, r, c, r2, c2, block, method, k, dtype,
            radius=M.REFINE_RADIUS, margin=2):
    """Batched version of :func:`matching.refine_by_intensity_interpolation`."""
    N = r.shape[0]
    lo, hi = block // 2, block - 1 - block // 2
    wt = xp.asarray(M._upsample_matrix(lo, hi, k, margin))
    ws = xp.asarray(M._upsample_matrix(lo + radius, hi + radius, k, margin))
    nt, ns = lo + hi + 1 + 2 * margin, lo + hi + 1 + 2 * (margin + radius)
    oy, ox = xp.zeros(N), xp.zeros(N)
    valid = xp.zeros(N, bool)
    ms = ws.shape[0]
    L = M._fast_len(ms)  # FFT size used by _ncc/_oc for these chips
    for sl in _chunks(N, L * L * 16 * 4):
        ct, it = _gather(xp, ra, r[sl] - lo - margin, c[sl] - lo - margin, nt)
        cs, is_ = _gather(xp, rb, r2[sl] - lo - radius - margin, c2[sl] - lo - radius - margin, ns)
        ok = it & is_ & _finite_chips(xp, ct) & _finite_chips(xp, cs)
        # resampling as two matrix products (float32 on the GPU: fast, precise enough)
        wtd, wsd = wt.astype(dtype), ws.astype(dtype)
        ct = xp.where(ok[:, None, None], ct, 0).astype(dtype)
        cs = xp.where(ok[:, None, None], cs, 0).astype(dtype)
        T = xp.matmul(xp.matmul(wtd[None], ct), wtd.T[None])
        S = xp.matmul(xp.matmul(wsd[None], cs), wsd.T[None])
        if method == "OC":
            surf, notex = _oc(xp, _orientation(xp, T), _orientation(xp, S), dtype)
        else:
            surf, notex = _ncc(xp, T, S, dtype)
        fi, fj, _, edge = _peaks(xp, surf)
        z = radius * k
        oy[sl] = (fi - z) / k
        ox[sl] = (fj - z) / k
        valid[sl] = ok & ~notex & ~edge
    return oy, ox, valid


# ----------------------------------------------------------------- match
def _match(xp, pa, pb, ra, rb, r, c, r2, c2, method, block, search, subpixel, upsample, dtype):
    """Batched :func:`matching.match_point`; dx/dy relative to (r2, c2)."""
    ref_size, search_size = M.chip_sizes(method, block, search)
    hr, hs = ref_size // 2, search_size // 2
    ref, in1 = _gather(xp, pa, r - hr, c - hr, ref_size)
    srch, in2 = _gather(xp, pb, r2 - hs, c2 - hs, search_size)
    ok = in1 & in2 & _finite_chips(xp, ref) & _finite_chips(xp, srch)
    fill = 0
    ref = xp.where(ok[:, None, None], ref, fill)
    srch = xp.where(ok[:, None, None], srch, fill)
    if method == "NCC":
        C, notex = _ncc(xp, ref, srch, dtype)
        zero = search_size // 2 - ref_size // 2
    elif method == "OC":
        C, notex = _oc(xp, ref, srch, dtype)
        zero = search_size // 2 - ref_size // 2
    else:
        C, notex = _pc(xp, ref, srch, dtype)
        zero = search_size // 2
    i, j, pk, edge = _peaks(xp, C)
    ratio = _peak_ratio(xp, C, i, j, pk)
    mode = subpixel
    if subpixel == "intensity":
        mode = "gaussian"  # fall-back where the refinement is not possible
    oy, ox = _subpixel(xp, C, i, j, mode)
    if subpixel == "intensity" and method in M.INTENSITY_METHODS and upsample > 1:
        sel = xp.nonzero(ok & ~notex & ~edge)[0]
        if sel.size:
            fy, fx, fv = _refine(xp, ra, rb, r[sel], c[sel], r2[sel] + i[sel] - zero,
                                 c2[sel] + j[sel] - zero, ref_size, method, int(upsample), dtype)
            oy[sel] = xp.where(fv, fy, oy[sel])
            ox[sel] = xp.where(fv, fx, ox[sel])
    oy, ox = xp.where(edge, 0.0, oy), xp.where(edge, 0.0, ox)
    flag = xp.where(edge, M.EDGE, M.OK)
    flag = xp.where(notex, M.NOTEXTURE, flag)
    flag = xp.where(ok, flag, M.NODATA).astype(xp.int8)
    good = flag == M.OK
    has = good | (flag == M.EDGE)
    dx = xp.where(has, j + ox - zero, xp.nan)
    dy = xp.where(has, i + oy - zero, xp.nan)
    pk = xp.where(has, pk, xp.nan)
    ratio = xp.where(has, ratio, xp.nan)
    return dx, dy, pk, ratio, flag


def match_tile_batched(xp, a, b, r, c, off_r, off_c, method, block, search, subpixel,
                       upsample=M.DEFAULT_UPSAMPLE, back=False, dtype=np.float32,
                       on_batch=None) -> dict:
    """Batched equivalent of :func:`corrsurf.tiles.match_tile` with array module ``xp``.

    The points are processed in batches whose chips and correlation surfaces
    fit in about ``POINT_BUDGET`` bytes of GPU memory. ``on_batch(k)`` is
    called after each batch with the number of points done so far (progress;
    it may raise to cancel).
    """
    n = len(r)
    da = xp.asarray(np.asarray(a, np.float32))
    db = xp.asarray(np.asarray(b, np.float32))
    if method == "OC":
        pa, pb = _orientation(xp, da), _orientation(xp, db)
    else:
        pa, pb = da, db
    ref_size, search_size = M.chip_sizes(method, block, search)
    per_point = 64 * (search_size ** 2 + ref_size ** 2)
    out = {k: np.full(n, np.nan, np.float32) for k in ("dx", "dy", "peak", "ratio", "back_error")}
    out["flag"] = np.full(n, M.NODATA, np.int8)
    r_all, c_all = np.asarray(r, np.int64), np.asarray(c, np.int64)
    or_all, oc_all = np.asarray(off_r, np.int64), np.asarray(off_c, np.int64)
    step = max(1, int(POINT_BUDGET // per_point))
    for k0 in range(0, n, step):
        sl = slice(k0, min(n, k0 + step))
        res = _match_batch(xp, pa, pb, da, db, xp.asarray(r_all[sl]), xp.asarray(c_all[sl]),
                           xp.asarray(or_all[sl]), xp.asarray(oc_all[sl]), method, block,
                           search, subpixel, upsample, back, dtype)
        for key, v in res.items():
            out[key][sl] = v
        if on_batch is not None:
            on_batch(sl.stop)
    return out


def _match_batch(xp, pa, pb, da, db, r, c, orr, occ, method, block, search, subpixel,
                 upsample, back, dtype) -> dict:
    n = r.shape[0]
    dx, dy, pk, ratio, flag = _match(xp, pa, pb, da, db, r, c, r + orr, c + occ, method, block,
                                     search, subpixel, upsample, dtype)
    dxr, dyr = dx + occ, dy + orr
    berr = xp.full(n, xp.nan)
    if back:
        sel = xp.nonzero(flag == M.OK)[0]
        if sel.size:
            ir = xp.rint(dyr[sel]).astype(xp.int64)
            ic = xp.rint(dxr[sel]).astype(xp.int64)
            bdx, bdy, _, _, bflag = _match(xp, pb, pa, db, da, r[sel] + ir, c[sel] + ic, r[sel],
                                           c[sel], method, block, search, subpixel, upsample, dtype)
            e = xp.hypot(bdx - ic + dxr[sel], bdy - ir + dyr[sel])
            e = xp.where(bflag == M.OK, e, xp.where(bflag == M.NODATA, xp.nan, xp.inf))
            berr[sel] = e
    return dict(dx=_host(dxr), dy=_host(dyr), peak=_host(pk), ratio=_host(ratio),
                flag=_host(flag), back_error=_host(berr))


# ---------------------------------------------------------------- self-test
def self_test(npoints: int = 2000, method: str = "NCC", subpixel: str = "gaussian",
              upsample: int = 10, block: int = 31, search: int = 61, cpu_points: int = 400) -> dict:
    """Compare GPU and CPU on a synthetic image and time both.

    Returns max differences (px), agreement of flags and points per second.
    """
    from .tiles import match_tile as cpu_match

    cp = _cupy()
    if cp is None:
        raise RuntimeError(f"GPU not available: {_CP_ERR}")
    rng = np.random.default_rng(1)
    margin = max(block, search) // 2 + 8
    side = int(math.ceil(math.sqrt(npoints))) * 12 + 2 * margin
    k = np.ones(5) / 5  # smoothed noise: texture with a well-defined correlation peak
    tex = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0,
                              rng.normal(size=(side + 8, side + 8)))
    a = (tex[4:-4, 4:-4] * 100 + 1000).astype(np.float32)
    b = np.roll(np.roll(a, 2, axis=0), -3, axis=1) + rng.normal(0, 1, a.shape).astype(np.float32)
    g = np.arange(margin, side - margin, 12)
    rr, cc = np.meshgrid(g, g, indexing="ij")
    rr, cc = rr.ravel()[:npoints], cc.ravel()[:npoints]
    z = np.zeros(rr.size, int)
    args = dict(a=a, b=b, r=rr, c=cc, off_r=z, off_c=z, method=method, block=block, search=search,
                subpixel=subpixel, upsample=upsample, back=False)
    match_tile(**dict(args, r=rr[:16], c=cc[:16], off_r=z[:16], off_c=z[:16]))  # warm-up
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    g_res = match_tile(**args)
    cp.cuda.Device().synchronize()
    t_gpu = time.perf_counter() - t0
    m = min(rr.size, max(1, cpu_points))
    t0 = time.perf_counter()
    c_res = cpu_match(**dict(args, r=rr[:m], c=cc[:m], off_r=z[:m], off_c=z[:m]))
    t_cpu = (time.perf_counter() - t0) * rr.size / m
    ok = (c_res["flag"] == 0) & (g_res["flag"][:m] == 0)
    return dict(device=device_name(), points=int(rr.size),
                flags_agree=float(np.mean(c_res["flag"] == g_res["flag"][:m])),
                max_dx_diff=float(np.max(np.abs(c_res["dx"][ok] - g_res["dx"][:m][ok]))) if ok.any() else float("nan"),
                max_dy_diff=float(np.max(np.abs(c_res["dy"][ok] - g_res["dy"][:m][ok]))) if ok.any() else float("nan"),
                gpu_points_per_s=rr.size / t_gpu, cpu_points_per_s_one_core=rr.size / t_cpu)


if __name__ == "__main__":  # python -m corrsurf.gpu
    ok, why = available()
    if not ok:
        print(f"GPU not available: {why}\n{install_hint()}")
    else:
        for meth in ("NCC", "OC", "PC"):
            r = self_test(4000, meth)
            print(f"{meth}: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                          for k, v in r.items()))
