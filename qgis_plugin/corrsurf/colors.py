"""Colour ramps (10 anchor colours each, interpolated) without matplotlib."""
from __future__ import annotations

import numpy as np

_HEX = {
    "Plasma": "0d0887 46039f 7201a8 9c179e bd3786 d8576b ed7953 fb9f3a fdca26 f0f921",
    "Viridis": "440154 482878 3e4989 31688e 26828e 1f9e89 35b779 6ece58 b5de2b fde725",
    "Magma": "000004 180f3d 440f76 721f81 9e2f7f cd4071 f1605d fd9668 feca8d fcfdbf",
    "Inferno": "000004 1b0c41 4a0c6b 781c6d a52c60 cf4446 ed6925 fb9b06 f7d13d fcffa4",
    "Turbo": "30123b 4662d7 36aaf9 1ae4b6 72fe5e c8ef34 faba39 f66b19 ca2a04 7a0403",
    "Cividis": "00224e 123570 3b496c 575d6d 707173 8a8678 a59c74 c3b369 e1cc55 fee838",
}
CMAPS = list(_HEX)


def _anchors(name):
    return np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in _HEX[name].split()], float)


def lut(name: str, n: int = 256) -> np.ndarray:
    """(n, 3) uint8 lookup table."""
    a = _anchors(name)
    x = np.linspace(0, 1, len(a))
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, x, a[:, k]) for k in range(3)], axis=1).round().astype(np.uint8)


def rgb(name: str, t: float) -> tuple:
    """Colour at position t in [0, 1] as an (r, g, b) tuple of ints."""
    a = _anchors(name)
    x = np.linspace(0, 1, len(a))
    t = float(min(max(t, 0.0), 1.0))
    return tuple(int(round(np.interp(t, x, a[:, k]))) for k in range(3))


def to_rgb8(arr: np.ndarray, cmap: str | None = None, lo=None, hi=None) -> np.ndarray:
    """Array -> (h, w, 3) uint8 image; grey with a 2-98 % stretch, or a colour map."""
    a = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(a)
    if lo is None or hi is None:
        if finite.any():
            lo, hi = np.percentile(a[finite], [2, 98]) if cmap is None else (a[finite].min(), a[finite].max())
        else:
            lo, hi = 0.0, 1.0
    if hi <= lo:
        hi = lo + 1.0
    idx = np.clip((np.where(finite, a, lo) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    if cmap is None:
        out = np.repeat(idx[..., None], 3, axis=2)
    else:
        out = lut(cmap)[idx]
    out[~finite] = (64, 64, 64)
    return np.ascontiguousarray(out)
