"""
Matching of all points of one image tile (pure NumPy, no GDAL/QGIS).

This is the unit of work that is run in the main process, in worker
processes (several CPU cores) or, in batched form, on the GPU.
"""
from __future__ import annotations

import math

import numpy as np

from . import matching as M


def make_tiles(rr: np.ndarray, cc: np.ndarray, size: int) -> list[np.ndarray]:
    """Group point indices by square tiles of ``size`` image pixels."""
    rr, cc = np.asarray(rr, int), np.asarray(cc, int)
    if rr.size == 0:
        return []
    size = max(1, int(size))
    tr, tc = (rr - rr.min()) // size, (cc - cc.min()) // size
    key = tr * (int(tc.max()) + 1) + tc
    order = np.argsort(key, kind="stable")
    ks = key[order]
    cuts = np.nonzero(np.diff(ks))[0] + 1
    return np.split(order, cuts)


def tile_size_for(rr, cc, workers: int, gpu: bool = False) -> int:
    """Tile edge length (px): big for the GPU, about 4 tiles per CPU worker otherwise."""
    if gpu:
        return 2048
    if workers <= 1 or len(rr) == 0:
        return 1024
    area = (int(np.ptp(rr)) + 1) * (int(np.ptp(cc)) + 1)
    return int(min(1024, max(256, math.sqrt(area / (4.0 * workers)))))


def window(rr, cc, pad: int):
    """(row0, col0, nrows, ncols) of the image window needed for these points."""
    r0, c0 = int(np.min(rr)) - pad, int(np.min(cc)) - pad
    return r0, c0, int(np.max(rr)) + pad + 1 - r0, int(np.max(cc)) + pad + 1 - c0


def empty_result(n: int) -> dict:
    dx = np.full(n, np.nan, np.float32)
    return dict(dx=dx, dy=dx.copy(), peak=dx.copy(), ratio=dx.copy(),
                flag=np.full(n, M.NODATA, np.int8), back_error=dx.copy())


def match_tile(a, b, r, c, off_r, off_c, method, block, search, subpixel,
               upsample=M.DEFAULT_UPSAMPLE, back=False) -> dict:
    """Match points (r, c) (tile coordinates) of tile ``a`` (image 1) in ``b`` (image 2).

    ``off_r``/``off_c`` shift the search windows. Returned ``dx``/``dy`` are raw
    pixel displacements (offsets included); ``back_error`` is the round-trip
    error of the back-matching check (NaN = not checked, inf = failed).
    """
    pa, pb = M.prepare(a, method), M.prepare(b, method)
    n = len(r)
    out = empty_result(n)
    dx, dy, peak, ratio, flag, berr = (out[k] for k in ("dx", "dy", "peak", "ratio", "flag",
                                                        "back_error"))
    for k in range(n):
        rk, ck = int(r[k]), int(c[k])
        orr, occ = int(off_r[k]), int(off_c[k])
        m = M.match_point(pa, pb, rk, ck, method, block, search, subpixel,
                          search_center=(rk + orr, ck + occ), raw1=a, raw2=b, upsample=upsample)
        flag[k], peak[k], ratio[k] = m.flag, m.peak, m.peak_ratio
        if not np.isfinite(m.dx):
            continue
        dxr, dyr = m.dx + occ, m.dy + orr
        dx[k], dy[k] = dxr, dyr
        if back and m.flag == M.OK:
            ir, ic = int(round(dyr)), int(round(dxr))
            mb = M.match_point(pb, pa, rk + ir, ck + ic, method, block, search, subpixel,
                               search_center=(rk, ck), raw1=b, raw2=a, upsample=upsample)
            if mb.flag == M.OK:
                berr[k] = math.hypot(mb.dx - ic + dxr, mb.dy - ir + dyr)
            elif mb.flag != M.NODATA:  # NODATA (image border): cannot be checked
                berr[k] = np.inf
    return out
