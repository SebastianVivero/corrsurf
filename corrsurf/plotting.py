"""Matplotlib drawing used by the GUI. No Qt imports, so it also works headless."""
from __future__ import annotations

import math

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon, Rectangle

from . import matching as M

AOI_COLOR = "#00e5ff"
MATCH_COLOR = "#ff3d00"
REJECT_COLOR = "#ff5252"


def stretch_limits(arr, lo: float = 2.0, hi: float = 98.0) -> tuple[float, float]:
    v = np.asarray(arr)[np.isfinite(arr)]
    if v.size == 0:
        return 0.0, 1.0
    a, b = np.percentile(v, [lo, hi])
    if b <= a:
        b = a + 1.0
    return float(a), float(b)


def auto_arrow_scale(res) -> float:
    return res.auto_arrow_scale()


def grid_extent(res) -> tuple[float, float, float, float]:
    gt = res.grid_transform
    ny, nx = res.shape
    x0, y0 = gt.to_map(0, 0)
    x1, y1 = gt.to_map(nx, ny)
    return (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))


def draw_background(ax, arr, extent, limits=None):
    lo, hi = limits if limits is not None else stretch_limits(arr)
    return ax.imshow(arr, extent=extent, cmap="gray", vmin=lo, vmax=hi,
                     interpolation="antialiased", zorder=1)


def draw_aoi(ax, aoi):
    from .pipeline import aoi_rings

    for ring in aoi_rings(aoi):
        ax.add_patch(Polygon(ring, closed=True, fill=False,
                             edgecolor=AOI_COLOR, lw=1.5, ls="--", zorder=5))


def draw_results(ax, cax, res, mode: str = "vectors", arrow_scale: float = 0.0,
                 show_rejected: bool = False, cmap: str = "plasma", vmax: float = 0.0,
                 max_arrows: int = 8000):
    """Draw vectors and/or a magnitude raster. Returns (arrow scale used, label)."""
    mag, label = res.magnitude()
    valid = res.valid
    vals = mag[valid]
    vmax_used = vmax if vmax > 0 else (float(np.percentile(vals, 99)) if vals.size else 1.0)
    norm = Normalize(0.0, max(vmax_used, 1e-9))
    mappable = None
    if mode in ("raster", "both"):
        grid = np.where(valid, mag, np.nan)
        mappable = ax.imshow(grid, extent=grid_extent(res), cmap=cmap, norm=norm,
                             alpha=0.8, interpolation="nearest", zorder=2)
    scale = arrow_scale if arrow_scale > 0 else auto_arrow_scale(res)
    if mode in ("vectors", "both") and valid.any():
        idx = np.flatnonzero(valid)
        if idx.size > max_arrows:
            idx = idx[:: int(math.ceil(idx.size / max_arrows))]
        x, y = res.x.ravel()[idx], res.y.ravel()[idx]
        u, v = res.east.ravel()[idx] * scale, res.north.ravel()[idx] * scale
        kw = dict(angles="xy", scale_units="xy", scale=1.0, width=0.0022, headwidth=3.5,
                  headlength=4.0, headaxislength=3.5, zorder=4)
        if mode == "both":
            ax.quiver(x, y, u, v, color="k", **kw)
        else:
            mappable = ax.quiver(x, y, u, v, mag.ravel()[idx], cmap=cmap, norm=norm, **kw)
    if show_rejected:
        rej = res.flag > M.OK
        ax.plot(res.x[rej], res.y[rej], "x", color=REJECT_COLOR, ms=3, mew=0.7,
                ls="none", zorder=4)
    cax.clear()
    if mappable is not None:
        cax.set_visible(True)
        cb = ax.figure.colorbar(mappable, cax=cax)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    else:
        cax.set_visible(False)
    return scale, label


def draw_inspector(fig, info: dict, method: str) -> None:
    """Reference block, search window and correlation surface of one point."""
    fig.clear()
    m = info["result"]
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.35, wspace=0.15,
                          left=0.08, right=0.92, top=0.86, bottom=0.08)
    a_ref, a_srch, a_surf = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    ref, srch = info["ref_chip"], info["search_chip"]
    for ax, img, title in ((a_ref, ref, "Reference (image 1)"), (a_srch, srch, "Search (image 2)")):
        if img is not None:
            lo, hi = stretch_limits(img)
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    n, size = info["ref_size"], info["search_size"]
    ctr = size // 2
    ok_shift = np.isfinite(m.dx)
    if method != "PC":
        off = size // 2 - n // 2
        a_srch.add_patch(Rectangle((off - 0.5, off - 0.5), n, n, fill=False, ec=AOI_COLOR,
                                   ls="--", lw=1))
        if ok_shift:
            a_srch.add_patch(Rectangle((off - 0.5 + m.dx, off - 0.5 + m.dy), n, n, fill=False,
                                       ec=MATCH_COLOR, lw=1.2))
    if ok_shift and (m.dx or m.dy):
        a_srch.annotate("", xy=(ctr + m.dx, ctr + m.dy), xytext=(ctr, ctr),
                        arrowprops=dict(arrowstyle="->", color=MATCH_COLOR, lw=1.3))
    if m.surface is not None:
        zi = m.zero_index
        h, w = m.surface.shape
        ext = (-zi[1] - 0.5, w - zi[1] - 0.5, h - zi[0] - 0.5, -zi[0] - 0.5)
        im = a_surf.imshow(m.surface, cmap="viridis", extent=ext, interpolation="nearest")
        a_surf.plot([0], [0], "o", mfc="none", mec="w", ms=6, mew=1)
        a_surf.plot([m.dx], [m.dy], "+", color=MATCH_COLOR, ms=12, mew=1.6)
        a_surf.set_xlabel("dx [px]", fontsize=8)
        a_surf.set_ylabel("dy [px]", fontsize=8)
        a_surf.tick_params(labelsize=7)
        a_surf.set_title(f"{M.METHODS[method]} surface", fontsize=8)
        cb = fig.colorbar(im, ax=a_surf, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)
    else:
        a_surf.axis("off")
        a_surf.text(0.5, 0.5, f"No correlation surface:\n{M.FLAG_NAMES[m.flag]}",
                    ha="center", va="center", fontsize=9, transform=a_surf.transAxes)
    if ok_shift:
        head = (f"dx {m.dx:+.2f} px   dy {m.dy:+.2f} px\npeak {m.peak:.3f}   "
                f"ratio {m.peak_ratio:.2f}   [{M.FLAG_NAMES[m.flag]}]")
    else:
        head = f"[{M.FLAG_NAMES[m.flag]}]"
    fig.suptitle(head, fontsize=9)
