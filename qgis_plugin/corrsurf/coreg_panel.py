"""Co-registration tab: stable ground -> shift / Helmert / affine transformation."""
from __future__ import annotations

import os

import numpy as np
from qgis.core import QgsCoordinateTransform, QgsGeometry, QgsProject
from qgis.gui import QgsFileWidget, QgsMapLayerComboBox
from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QAbstractItemView, QCheckBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .compat import FILE_MODE, GEOM_POLYGON, MSG_INFO, MSG_SUCCESS, MSG_WARNING, POINT_FILTER, POLYGON_FILTER
from .engine import matching as M
from .engine.coreg import MODELS, CoregTransform, fit_stable, read_xy_file
from .engine.pipeline import DEFAULT_MIN_PEAK, Settings
from .layers import CoregLayers
from .maptools import dispose, make_band

STABLE_COLOR = QColor(40, 180, 80)
COLUMNS = ["Use", "Point", "X", "Y", "Res. x", "Res. y", "|Res.|", "Peak", "Status"]
REMEMBER = ("coreg_spacing", "coreg_method", "coreg_block", "coreg_search", "coreg_min_peak",
            "coreg_model", "coreg_k_sigma", "coreg_max_residual")


def _num_item(value, decimals=3):
    it = QTableWidgetItem()
    if value is not None and np.isfinite(value):
        it.setData(Qt.ItemDataRole.DisplayRole, round(float(value), decimals))
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


class CoregPanel(QWidget):
    """Builds and runs the stable-ground co-registration for the dock."""

    def __init__(self, dock):
        super().__init__()
        self.dock = dock
        self.canvas = dock.canvas
        self.geom = None  # stable area drawn on the map ...
        self.geom_crs = None  # ... and its CRS
        self.result = None  # last CoregResult (with matched points)
        self.layers = None
        self._filling = False
        self.band = make_band(self.canvas, fill_alpha=35)
        self.band.setStrokeColor(STABLE_COLOR)
        self.band.setFillColor(QColor(40, 180, 80, 35))
        self._refit_timer = QTimer(self)
        self._refit_timer.setSingleShot(True)
        self._refit_timer.setInterval(300)
        self._refit_timer.timeout.connect(self.refit)
        self._build()

    # ------------------------------------------------------------- UI
    def _build(self):
        from .dock import _combo, _dspin, _info_label, _spin

        v = QVBoxLayout(self)
        self.chk_apply = QCheckBox("Apply co-registration when measuring")
        self.chk_apply.setEnabled(False)
        self.chk_apply.setToolTip("Corrects every measured position for the shift / scale / "
                                  "rotation between the images (compute it first)")
        self.chk_apply.toggled.connect(lambda _c: self.dock.update_info())
        v.addWidget(self.chk_apply)

        g = QGroupBox("Stable ground")
        f = QFormLayout(g)
        self.cmb_source = _combo([("drawn", "Stable area drawn on the map"),
                                  ("layer", "Stable area from a polygon layer"),
                                  ("points", "Stable points from a point layer"),
                                  ("file", "Stable points from an XY text file")])
        self.cmb_source.currentIndexChanged.connect(lambda _i: self._source_changed())
        f.addRow("Source", self.cmb_source)
        row = QHBoxLayout()
        self.btn_poly = QPushButton("Draw polygon")
        self.btn_rect = QPushButton("Draw rectangle")
        self.btn_clear = QPushButton("Clear")
        self.btn_poly.clicked.connect(lambda: self.dock.start_drawing("polygon", self._on_drawn))
        self.btn_rect.clicked.connect(lambda: self.dock.start_drawing("rectangle", self._on_drawn))
        self.btn_clear.clicked.connect(self.clear_area)
        for b in (self.btn_poly, self.btn_rect, self.btn_clear):
            row.addWidget(b)
        f.addRow(row)
        self.cmb_poly = QgsMapLayerComboBox()
        self.cmb_poly.setFilters(POLYGON_FILTER)
        self.cmb_points = QgsMapLayerComboBox()
        self.cmb_points.setFilters(POINT_FILTER)
        self.chk_selected = QCheckBox("Selected features only")
        self.file = QgsFileWidget()
        self.file.setStorageMode(FILE_MODE)
        self.file.setFilter("Text files (*.txt *.csv *.dat *.xy *.asc);;All files (*)")
        self.file.setToolTip("X Y in the CRS of image 1; first two columns are read, other "
                             "columns and header lines are ignored")
        self.sp_spacing = _spin(1, 10000, 20, 1, " px", tip="Grid spacing inside the stable area")
        f.addRow("Polygon layer", self.cmb_poly)
        f.addRow("Point layer", self.cmb_points)
        f.addRow(self.chk_selected)
        f.addRow("XY file", self.file)
        f.addRow("Grid spacing", self.sp_spacing)
        v.addWidget(g)

        g = QGroupBox("Matching on stable ground")
        f = QFormLayout(g)
        self.cmb_method = _combo(list(M.METHODS.items()))
        self.cmb_method.currentIndexChanged.connect(lambda _i: self._method_changed())
        self.sp_block = _spin(3, 1001, 21, 2, " px", tip="Typically 10-30 px")
        self.sp_search = _spin(8, 2001, 61, 2, " px",
                               tip="At least the block plus twice the expected misregistration")
        self.sp_minpeak = _dspin(-1, 1, 0.6, 0.05, 2, tip="Minimum correlation for stable points")
        f.addRow("Method", self.cmb_method)
        f.addRow("Reference block", self.sp_block)
        f.addRow("Search window", self.sp_search)
        f.addRow("Min. peak", self.sp_minpeak)
        v.addWidget(g)

        g = QGroupBox("Transformation")
        f = QFormLayout(g)
        self.cmb_model = _combo(list(MODELS.items()))
        self.sp_k = _dspin(0, 20, 3.0, 0.5, 1, " x RMS", special="off",
                           tip="Automatically reject points whose residual exceeds k x RMS")
        self.sp_maxres = _dspin(0, 1e6, 0, 0.1, 2, " m", special="off",
                                tip="Reject points whose residual exceeds this value")
        f.addRow("Model", self.cmb_model)
        f.addRow("Outliers", self.sp_k)
        f.addRow("Max. residual", self.sp_maxres)
        for w in (self.cmb_model,):
            w.currentIndexChanged.connect(lambda _i: self._params_changed())
        for w in (self.sp_k, self.sp_maxres, self.sp_minpeak):
            w.valueChanged.connect(lambda _v: self._params_changed())
        v.addWidget(g)

        row = QHBoxLayout()
        self.btn_compute = QPushButton("Compute co-registration")
        self.btn_compute.setStyleSheet("font-weight: bold;")
        self.btn_compute.clicked.connect(self.compute)
        self.btn_report = QPushButton("Save report...")
        self.btn_report.setEnabled(False)
        self.btn_report.clicked.connect(self.save_report)
        row.addWidget(self.btn_compute, 1)
        row.addWidget(self.btn_report)
        v.addLayout(row)
        self.lbl_result = _info_label("Not computed.")
        self.lbl_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.lbl_result)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.setMinimumHeight(160)
        self.table.setToolTip("Untick points to exclude them; the transformation is re-fitted "
                              "immediately. Click a column header to sort (e.g. by |Res.|).")
        self.table.itemChanged.connect(self._item_changed)
        v.addWidget(self.table, 1)
        self._source_changed()

    # --------------------------------------------------------- settings
    def to_settings(self, s: Settings):
        s.coreg_spacing = self.sp_spacing.value()
        s.coreg_method = self.cmb_method.currentData()
        s.coreg_block = self.sp_block.value()
        s.coreg_search = self.sp_search.value()
        s.coreg_min_peak = self.sp_minpeak.value()
        s.coreg_model = self.cmb_model.currentData()
        s.coreg_k_sigma = self.sp_k.value()
        s.coreg_max_residual = self.sp_maxres.value()
        s.coreg_enabled = self.chk_apply.isChecked() and bool(s.coreg_transform)

    def from_settings(self, d: dict):
        from .dock import _set_combo

        self._filling = True
        try:
            if "coreg_method" in d:
                _set_combo(self.cmb_method, d["coreg_method"])
            if "coreg_model" in d:
                _set_combo(self.cmb_model, d["coreg_model"])
            for key, w in (("coreg_spacing", self.sp_spacing), ("coreg_block", self.sp_block),
                           ("coreg_search", self.sp_search)):
                if key in d:
                    w.setValue(int(d[key]))
            for key, w in (("coreg_min_peak", self.sp_minpeak), ("coreg_k_sigma", self.sp_k),
                           ("coreg_max_residual", self.sp_maxres)):
                if key in d:
                    w.setValue(float(d[key]))
        finally:
            self._filling = False

    def restore(self, s: Settings, image_crs):
        """Restore the stable source and the transformation from loaded settings."""
        from .dock import _set_combo

        self.from_settings(s.to_dict())
        if s.coreg_source == "polygon" and s.coreg_aoi and image_crs is not None:
            from .engine.pipeline import aoi_rings

            from qgis.core import QgsPointXY

            polys = [[[QgsPointXY(float(x), float(y)) for x, y in ring]] for ring in aoi_rings(s.coreg_aoi)]
            self.geom, self.geom_crs = QgsGeometry.fromMultiPolygonXY(polys), image_crs
            _set_combo(self.cmb_source, "drawn")
        elif s.coreg_source == "points" and s.coreg_points and image_crs is not None:
            lyr = self.dock.points_layer(s.coreg_points, image_crs, "stable points (from settings)")
            self.cmb_points.setLayer(lyr)
            _set_combo(self.cmb_source, "points")
        self._source_changed()
        t = CoregTransform.from_dict(s.coreg_transform)
        self.result = None
        self.table.setRowCount(0)
        if t is not None:
            self.dock.project.settings.coreg_transform = t.to_dict()
            self.chk_apply.setEnabled(True)
            self.chk_apply.setChecked(bool(s.coreg_enabled))
            self.lbl_result.setText("Loaded from settings: " + _describe(t))
        else:
            self.invalidate("Not computed.")

    # ------------------------------------------------------------ source
    def _source_changed(self):
        src = self.cmb_source.currentData()
        for w in (self.btn_poly, self.btn_rect, self.btn_clear):
            w.setEnabled(src == "drawn")
        self.cmb_poly.setEnabled(src == "layer")
        self.cmb_points.setEnabled(src == "points")
        self.chk_selected.setEnabled(src in ("layer", "points"))
        self.file.setEnabled(src == "file")
        self.sp_spacing.setEnabled(src in ("drawn", "layer"))
        self.show_area()

    def _on_drawn(self, geom):
        from .dock import _set_combo

        self.geom = geom
        self.geom_crs = self.canvas.mapSettings().destinationCrs()
        _set_combo(self.cmb_source, "drawn")
        self.show_area()

    def clear_area(self):
        self.geom = None
        self.show_area()

    def show_area(self, *args):
        if self.band is None:
            return
        self.band.reset(GEOM_POLYGON)
        if self.cmb_source.currentData() != "drawn" or self.geom is None:
            return
        g = QgsGeometry(self.geom)
        dst = self.canvas.mapSettings().destinationCrs()
        if self.geom_crs is not None and self.geom_crs != dst:
            g.transform(QgsCoordinateTransform(self.geom_crs, dst, QgsProject.instance()))
        self.band.setToGeometry(g, None)

    def resolve(self, s: Settings, image_crs):
        """Fill ``coreg_source`` / ``coreg_aoi`` / ``coreg_points`` (image-1 CRS)."""
        from .dock import geometry_rings

        src = self.cmb_source.currentData()
        sel = self.chk_selected.isChecked()
        if src == "drawn":
            if self.geom is None:
                raise ValueError("Draw the stable area first (Draw polygon / Draw rectangle).")
            g = QgsGeometry(self.geom)
            if self.geom_crs is not None and self.geom_crs != image_crs:
                g.transform(QgsCoordinateTransform(self.geom_crs, image_crs, QgsProject.instance()))
            s.coreg_source, s.coreg_aoi, s.coreg_points = "polygon", geometry_rings(g), []
        elif src == "layer":
            lyr = self.cmb_poly.currentLayer()
            if lyr is None:
                raise ValueError("Choose a polygon layer with the stable area.")
            s.coreg_source, s.coreg_points = "polygon", []
            s.coreg_aoi = self.dock.layer_rings(lyr, sel, image_crs)
        elif src == "points":
            lyr = self.cmb_points.currentLayer()
            if lyr is None:
                raise ValueError("Choose a point layer with stable points.")
            s.coreg_source, s.coreg_aoi = "points", []
            s.coreg_points = self.dock.layer_points(lyr, sel, image_crs)
        else:
            path = self.file.filePath()
            if not path or not os.path.exists(path):
                raise ValueError("Choose an XY text file with stable points.")
            s.coreg_source, s.coreg_aoi = "points", []
            s.coreg_points = read_xy_file(path).tolist()
        if s.coreg_source == "polygon" and not s.coreg_aoi:
            raise ValueError("The stable area is empty.")
        if s.coreg_source == "points" and not s.coreg_points:
            raise ValueError("No stable points found.")

    # ----------------------------------------------------------- compute
    def _method_changed(self):
        if not self._filling:
            self.sp_minpeak.setValue(DEFAULT_MIN_PEAK[self.cmb_method.currentData()])

    def compute(self):
        d = self.dock
        if not d.project.ready():
            d.bar("Choose image 1 and image 2 first.", MSG_WARNING)
            return
        s = d.settings_from_ui()
        try:
            self.resolve(s, d.layer(1).crs())
            M.validate_sizes(s.coreg_method, s.coreg_block, s.coreg_search)
        except ValueError as exc:
            d.bar(str(exc), MSG_WARNING)
            return
        s.coreg_exclude = []
        d.start_task(Settings.from_dict(s.to_dict()), self._on_done, job="coreg")

    def _on_done(self, task):
        d = self.dock
        if task.results is None:
            if task.error:
                d.fail("Co-registration failed", task.error)
            else:
                d.bar("Co-registration cancelled.", MSG_INFO)
            return
        self.result = task.results
        d.project.coreg = self.result
        self._accept(self.result, first=True)

    def _accept(self, cr, first=False):
        d = self.dock
        s = d.project.settings
        s.coreg_transform = cr.transform.to_dict()
        self.chk_apply.setEnabled(True)
        if first:
            self.chk_apply.setChecked(True)
        self.btn_report.setEnabled(True)
        self.lbl_result.setText(cr.summary() + "\n" + _describe(cr.transform, cr.stats()))
        self.fill_table(cr)
        try:
            if self.layers is None:
                self.layers = CoregLayers(d.layer(1).crs())
            self.layers.update(cr)
        except Exception as exc:  # layers are a convenience; never block the result
            d.log(f"Could not draw the stable points: {exc}", MSG_WARNING)
        d.log("Co-registration\n" + cr.report())
        if d.project.results is not None:
            d.bar("Co-registration updated. Run the matching again to apply it.", MSG_INFO)
        else:
            d.bar(cr.summary(), MSG_SUCCESS, 8)
        d.update_info()

    def _params_changed(self):
        if not self._filling and self.result is not None:
            self._refit_timer.start()

    def _item_changed(self, item):
        if self._filling or item.column() != 0 or self.result is None:
            return
        self._refit_timer.start()

    def refit(self):
        if self.result is None:
            return
        d = self.dock
        s = d.settings_from_ui()
        excluded = []
        for r in range(self.table.rowCount()):
            use = self.table.item(r, 0)
            idx = self.table.item(r, 1).data(Qt.ItemDataRole.UserRole)
            if use is not None and (use.flags() & Qt.ItemFlag.ItemIsUserCheckable) \
                    and use.checkState() != Qt.CheckState.Checked \
                    and self.result.status[int(idx)] in ("used", "excluded (manual)"):
                excluded.append(int(idx))
        s.coreg_exclude = sorted(excluded)
        try:
            cr = fit_stable(self.result.points, s.coreg_model, s.coreg_min_peak,
                            s.back_tolerance if s.back_matching else 0.0, s.coreg_k_sigma,
                            s.coreg_max_residual, s.coreg_exclude)
        except ValueError as exc:
            d.bar(str(exc), MSG_WARNING)
            return
        self.result = cr
        d.project.coreg = cr
        self._accept(cr)

    # ------------------------------------------------------------- table
    def fill_table(self, cr):
        self._filling = True
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(cr.status))
        res = np.hypot(cr.vx, cr.vy)
        for i, st in enumerate(cr.status):
            use = QTableWidgetItem()
            checkable = st in ("used", "outlier (auto)", "excluded (manual)")
            if checkable:
                use.setFlags((use.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsEditable)
                use.setCheckState(Qt.CheckState.Checked if st != "excluded (manual)"
                                  else Qt.CheckState.Unchecked)
            else:
                use.setFlags(use.flags() & ~Qt.ItemFlag.ItemIsUserCheckable & ~Qt.ItemFlag.ItemIsEditable)
            num = _num_item(i + 1, 0)
            num.setData(Qt.ItemDataRole.UserRole, i)
            items = [use, num, _num_item(cr.x1[i], 2), _num_item(cr.y1[i], 2),
                     _num_item(cr.vx[i], 4), _num_item(cr.vy[i], 4), _num_item(res[i], 4),
                     _num_item(cr.peak[i], 3), QTableWidgetItem(st)]
            for c, it in enumerate(items):
                t.setItem(i, c, it)
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()
        self._filling = False

    # ------------------------------------------------------------- misc
    def save_report(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save co-registration report",
                                              "coregistration_report.txt", "Text (*.txt)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.result.report() + "\n")
        csv_path = os.path.splitext(path)[0] + "_points.csv"
        self.result.write_csv(csv_path)
        self.dock.bar(f"Report saved: {os.path.basename(path)} and {os.path.basename(csv_path)}",
                      MSG_SUCCESS, 6)

    def invalidate(self, text="Not computed."):
        """Forget the transformation (e.g. when the images change)."""
        self.result = None
        self.dock.project.settings.coreg_transform = {}
        self.chk_apply.setChecked(False)
        self.chk_apply.setEnabled(False)
        self.btn_report.setEnabled(False)
        self.table.setRowCount(0)
        self.lbl_result.setText(text)

    def cleanup(self):
        self._refit_timer.stop()
        dispose(self.canvas, self.band)
        self.band = None


def _describe(t: CoregTransform, stats=None) -> str:
    txt = f"Shift dx dy: {t.tx:+.4f} / {t.ty:+.4f} m"
    if t.model != "shift":
        txt += f"  |  scale {t.scale:.8f}  |  rotation {t.rotation_deg:+.6f}° (ccw)"
    if stats:
        txt += (f"\nResiduals RMS x, y, xy: {stats['rms'][0]:.3f}, {stats['rms'][1]:.3f}, "
                f"{stats['rms'][2]:.3f} m")
    return txt
