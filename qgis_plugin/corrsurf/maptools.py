"""Map tools for drawing the area of interest on the QGIS map canvas."""
from __future__ import annotations

from qgis.core import QgsGeometry, QgsRectangle
from qgis.gui import QgsMapTool, QgsRubberBand
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor

from .compat import GEOM_POLYGON

AOI_COLOR = QColor(0, 229, 255)


def make_band(canvas, fill_alpha: int = 40, dashed: bool = False) -> QgsRubberBand:
    rb = QgsRubberBand(canvas, GEOM_POLYGON)
    rb.setStrokeColor(AOI_COLOR)
    rb.setFillColor(QColor(0, 229, 255, fill_alpha))
    rb.setWidth(2)
    if dashed:
        rb.setLineStyle(Qt.PenStyle.DashLine)
    return rb


class PolygonTool(QgsMapTool):
    """Left click adds a vertex; right click or Enter closes; Backspace undoes; Esc cancels."""

    finished = pyqtSignal(object)  # QgsGeometry in canvas CRS

    def __init__(self, canvas):
        super().__init__(canvas)
        self.points = []
        self.rb = make_band(canvas)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _draw(self, moving=None):
        self.rb.reset(GEOM_POLYGON)
        pts = self.points + ([moving] if moving is not None else [])
        for i, p in enumerate(pts):
            self.rb.addPoint(p, i == len(pts) - 1)

    def canvasMoveEvent(self, e):
        if self.points:
            self._draw(e.mapPoint())

    def canvasReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.points.append(e.mapPoint())
            self._draw()
        elif e.button() == Qt.MouseButton.RightButton:
            self._finish()

    def keyPressEvent(self, e):
        key = e.key()
        if key == Qt.Key.Key_Escape:
            self.reset()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._finish()
        elif key == Qt.Key.Key_Backspace and self.points:
            self.points.pop()
            self._draw()

    def _finish(self):
        pts = list(self.points)
        self.reset()
        if len(pts) >= 3:
            self.finished.emit(QgsGeometry.fromPolygonXY([pts + [pts[0]]]))

    def reset(self):
        self.points = []
        self.rb.reset(GEOM_POLYGON)

    def deactivate(self):
        self.reset()
        super().deactivate()


class RectangleTool(QgsMapTool):
    """Press, drag and release to draw a rectangle."""

    finished = pyqtSignal(object)  # QgsGeometry in canvas CRS

    def __init__(self, canvas):
        super().__init__(canvas)
        self.start = None
        self.rb = make_band(canvas)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def canvasPressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.start = e.mapPoint()

    def canvasMoveEvent(self, e):
        if self.start is not None:
            self.rb.setToGeometry(QgsGeometry.fromRect(QgsRectangle(self.start, e.mapPoint())), None)

    def canvasReleaseEvent(self, e):
        if self.start is None or e.button() != Qt.MouseButton.LeftButton:
            return
        rect = QgsRectangle(self.start, e.mapPoint())
        self.start = None
        self.rb.reset(GEOM_POLYGON)
        if rect.width() > 0 and rect.height() > 0:
            self.finished.emit(QgsGeometry.fromRect(rect))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.start = None
            self.rb.reset(GEOM_POLYGON)

    def deactivate(self):
        self.start = None
        self.rb.reset(GEOM_POLYGON)
        super().deactivate()


def dispose(canvas, *items):
    """Remove rubber bands / vertex markers from the canvas scene."""
    for it in items:
        if it is not None:
            try:
                canvas.scene().removeItem(it)
            except Exception:  # already gone
                pass
