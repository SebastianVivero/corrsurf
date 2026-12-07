"""Point inspector: reference block, search window and correlation surface (pure Qt)."""
from __future__ import annotations

import math

import numpy as np
from qgis.PyQt.QtCore import QPointF, QRectF, Qt
from qgis.PyQt.QtGui import QColor, QImage, QPainter, QPen
from qgis.PyQt.QtWidgets import QGridLayout, QLabel, QSizePolicy, QWidget

from .colors import to_rgb8

CYAN = QColor(0, 229, 255)
RED = QColor(255, 61, 0)
WHITE = QColor(255, 255, 255)
TITLE_H = 16
MARGIN = 3


def fit_rect(width: float, height: float, rows: int, cols: int):
    """(offset_x, offset_y, scale) that fits an array into the drawing area below the title."""
    aw, ah = max(width - 2 * MARGIN, 1), max(height - TITLE_H - 2 * MARGIN, 1)
    s = min(aw / max(cols, 1), ah / max(rows, 1))
    ox = (width - cols * s) / 2.0
    oy = TITLE_H + MARGIN + (ah - rows * s) / 2.0
    return ox, oy, s


class ArrayView(QWidget):
    """Shows a 2-D array as an image with simple vector overlays in array coordinates.

    Overlay items (array coordinates, pixel edges; pixel (i, j) spans j..j+1, i..i+1):
    ``("rect", x, y, w, h, color, dashed)``, ``("arrow", x0, y0, x1, y1, color)``,
    ``("cross", x, y, color)``, ``("circle", x, y, color)``.
    """

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.title = title
        self.image = None
        self.shape = (1, 1)
        self.overlay = []
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_array(self, arr, cmap=None, overlay=None, title=None):
        if title is not None:
            self.title = title
        if arr is None:
            self.image, self.overlay = None, []
        else:
            rgb = to_rgb8(arr, cmap)
            h, w = rgb.shape[:2]
            self.image = QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self.shape = (h, w)
            self.overlay = list(overlay or [])
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor(250, 250, 250))
        p.setPen(QColor(40, 40, 40))
        tw = p.fontMetrics().horizontalAdvance(self.title)
        p.drawText(QPointF(max(0.0, (self.width() - tw) / 2.0), TITLE_H - 4.0), self.title)
        if self.image is not None:
            ox, oy, s = fit_rect(self.width(), self.height(), *self.shape)
            target = QRectF(ox, oy, self.shape[1] * s, self.shape[0] * s)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            p.drawImage(target, self.image)

            def pt(x, y):
                return QPointF(ox + x * s, oy + y * s)

            for item in self.overlay:
                kind = item[0]
                if kind == "rect":
                    _, x, y, w, h, color, dashed = item
                    pen = QPen(color, 1.5)
                    if dashed:
                        pen.setStyle(Qt.PenStyle.DashLine)
                    p.setPen(pen)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRect(QRectF(pt(x, y), pt(x + w, y + h)))
                elif kind == "arrow":
                    _, x0, y0, x1, y1, color = item
                    a, b = pt(x0, y0), pt(x1, y1)
                    p.setPen(QPen(color, 2))
                    p.drawLine(a, b)
                    ang = math.atan2(b.y() - a.y(), b.x() - a.x())
                    for da in (2.6, -2.6):
                        p.drawLine(b, QPointF(b.x() + 7 * math.cos(ang + da), b.y() + 7 * math.sin(ang + da)))
                elif kind == "cross":
                    _, x, y, color = item
                    c = pt(x, y)
                    p.setPen(QPen(color, 2))
                    p.drawLine(QPointF(c.x() - 7, c.y()), QPointF(c.x() + 7, c.y()))
                    p.drawLine(QPointF(c.x(), c.y() - 7), QPointF(c.x(), c.y() + 7))
                elif kind == "circle":
                    _, x, y, color = item
                    p.setPen(QPen(color, 1.5))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(pt(x, y), 5.0, 5.0)
        p.end()


def overlays(info: dict, method: str):
    """Overlay items for the search window and the correlation surface."""
    m = info["result"]
    n, size = info["ref_size"], info["search_size"]
    ok = np.isfinite(m.dx)
    search_items, surf_items = [], []
    c = size // 2 + 0.5
    if method != "PC":
        off = size // 2 - n // 2
        search_items.append(("rect", off, off, n, n, CYAN, True))
        if ok:
            search_items.append(("rect", off + m.dx, off + m.dy, n, n, RED, False))
    if ok and (abs(m.dx) > 0.05 or abs(m.dy) > 0.05):
        search_items.append(("arrow", c, c, c + m.dx, c + m.dy, RED))
    if m.surface is not None and m.zero_index is not None:
        zi, zj = m.zero_index
        surf_items.append(("circle", zj + 0.5, zi + 0.5, WHITE))
        if ok:
            surf_items.append(("cross", zj + m.dx + 0.5, zi + m.dy + 0.5, RED))
    return search_items, surf_items


class InspectorWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        self.v_ref = ArrayView("Reference (image 1)")
        self.v_search = ArrayView("Search (image 2)")
        self.v_surf = ArrayView("Correlation surface")
        self.text = QLabel("Click 'Inspect point', then click on the map.")
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        grid.addWidget(self.v_ref, 0, 0)
        grid.addWidget(self.v_search, 0, 1)
        grid.addWidget(self.v_surf, 1, 0, 1, 2)
        grid.addWidget(self.text, 2, 0, 1, 2)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)

    def show_result(self, info: dict, method: str, text: str):
        m = info["result"]
        search_items, surf_items = overlays(info, method)
        self.v_ref.set_array(info["ref_chip"])
        self.v_search.set_array(info["search_chip"], overlay=search_items)
        if m.surface is not None:
            lo, hi = float(np.nanmin(m.surface)), float(np.nanmax(m.surface))
            self.v_surf.set_array(m.surface, "Viridis", surf_items,
                                  title=f"Correlation surface ({lo:.2f} to {hi:.2f})")
        else:
            self.v_surf.set_array(None, title="No correlation surface")
        self.text.setText(text)
