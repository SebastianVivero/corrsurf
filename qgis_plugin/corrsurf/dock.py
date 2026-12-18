"""CorrSurf dock widget: the plugin's user interface inside QGIS."""
from __future__ import annotations

import contextlib
import datetime as _dt
import math
import os
import traceback

from qgis.core import (
    QgsApplication, QgsCoordinateTransform, QgsGeometry, QgsMessageLog, QgsPointXY,
    QgsProject, QgsRasterLayer, QgsSettings,
)
from qgis.gui import (
    QgsDockWidget, QgsFileWidget, QgsMapLayerComboBox, QgsMapToolEmitPoint,
    QgsRasterBandComboBox, QgsVertexMarker,
)
from qgis.PyQt.QtCore import QDate, Qt, QTimer
from qgis.PyQt.QtWidgets import (
    QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from .engine import raster as _raster

_raster.BACKENDS = ["gdal"]  # use QGIS' own GDAL only

from . import colors  # noqa: E402
from .compat import (  # noqa: E402
    DIRECTORY_MODE, GEOM_POLYGON, ICON_CROSS, MSG_CRITICAL, MSG_INFO, MSG_SUCCESS,
    MSG_WARNING, POLYGON_FILTER, RASTER_FILTER,
)
from .engine import __version__  # noqa: E402
from .engine import gpu as _gpu  # noqa: E402
from .engine import matching as M  # noqa: E402
from .engine import parallel as _parallel  # noqa: E402
from .engine.export import export_all  # noqa: E402
from .engine.pipeline import DEFAULT_MIN_PEAK, Project, Settings, azimuth_in_range  # noqa: E402
from .engine.raster import date_from_filename  # noqa: E402
from .coreg_panel import REMEMBER as COREG_REMEMBER  # noqa: E402
from .coreg_panel import CoregPanel  # noqa: E402
from .inspector import InspectorWidget  # noqa: E402
from .layers import LayerOptions, ResultLayers  # noqa: E402
from .maptools import AOI_COLOR, PolygonTool, RectangleTool, dispose, make_band  # noqa: E402
from .task import CallTask, MatchTask  # noqa: E402

TAG = "CorrSurf"
SETTINGS_KEY = "CorrSurf/last_settings"
# Parameters remembered between QGIS sessions (paths, dates and areas are not).
REMEMBER = ("method", "block_size", "search_size", "grid_spacing", "subpixel", "upsample", "prefilter",
            "highpass_sigma", "min_peak", "min_peak_ratio", "min_displacement_px",
            "max_displacement_px", "azimuth_filter", "azimuth_min", "azimuth_max", "median_filter",
            "median_window", "median_threshold", "workers", "compute",
            "back_matching", "back_tolerance") + COREG_REMEMBER

GUIDE = """
<h3>CorrSurf quick guide</h3>
<p>by Sebasti&aacute;n Vivero &middot; GPL-3.0-or-later</p>
<ol>
<li><b>Input</b>: choose the earlier raster as <i>Image 1</i> and the later one as
<i>Image 2</i> (layers loaded in QGIS). Dates are read from layer or file names when
possible; tick <i>Use dates</i> to get velocities in m/yr.</li>
<li><b>Area of interest</b>: whole image, a polygon drawn on the map (left click adds
vertices, right click or Enter closes, Backspace undoes, Esc cancels), a rectangle, or
the (selected) features of a polygon layer.</li>
<li><b>Co-registration</b> (optional, as in CIAS): features on stable ground (a drawn
area, a polygon or point layer, or an XY text file) are matched and a shift, Helmert
(shift, scale, rotation) or affine transformation from image 1 to image 2 is fitted. Check
the residuals, untick outliers, then keep <i>Apply co-registration</i> switched on: every
measured position is then corrected for the misregistration.</li>
<li><b>Matching</b>: method and window sizes. The search window must cover the block plus
twice the largest expected displacement. <i>Back-matching</i> matches every point again
from image 2 back to image 1 and rejects points that do not return to their start.</li>
<li><b>Sub-pixel</b>: curve fits (parabolic, Gaussian, 2-D quadratic) locate the peak on the
correlation surface. <i>Bi-cubic intensity interpolation</i> (Debella-Gilo &amp; Kaab 2011)
first matches at pixel level, then resamples the reference block and a +/-1 pixel search area
to 1/k pixel with bi-cubic convolution and correlates again; it is the most accurate of the
approaches compared in that study, but slower.</li>
<li><b>Inspect point</b>: click on the map to test the settings on one point. A good match
shows one sharp peak in the correlation surface.</li>
<li><b>Run</b>: the matching runs in the background (see the QGIS task manager). Results
are added as a layer group: arrows coloured by velocity, rejected points and a
velocity raster.</li>
<li><b>Speed</b>: large grids are matched by several CPU processes in parallel
(<i>CPU processes</i>, auto = all cores but two). With an NVIDIA graphics card and the
CuPy package, <i>Compute on: GPU</i> matches whole tiles at once; <i>Test GPU</i> checks
the card and compares its speed and results with the CPU. If the GPU can't be used, the
CPU is used automatically.</li>
<li><b>Filters</b> and <b>Display</b> settings update the layers immediately, without
re-running the matching.</li>
<li><b>Export</b> writes CSV, GeoJSON (points and true-length vectors), a multi-band
GeoTIFF grid and a metadata file.</li>
</ol>
<p>Images must be co-registered and orthorectified, preferably in a metric CRS (e.g. UTM).
NCC: classic cross-correlation. OC: orientation correlation, robust to illumination and
shadow changes. PC: phase correlation; uses one window (the search size).</p>
"""


# ------------------------------------------------------------------ widgets
def _spin(lo, hi, value, step=1, suffix="", special=None, tip=""):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    if special:
        w.setSpecialValueText(special)
    w.setToolTip(tip)
    return w


def _dspin(lo, hi, value, step=0.1, decimals=2, suffix="", special=None, tip=""):
    w = QDoubleSpinBox()
    w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    if special:
        w.setSpecialValueText(special)
    w.setToolTip(tip)
    return w


def _combo(items, tip=""):
    w = QComboBox()
    for data, text in items:
        w.addItem(text, data)
    w.setToolTip(tip)
    return w


def _set_combo(w, data):
    i = w.findData(data)
    if i >= 0:
        w.setCurrentIndex(i)


def _info_label(text=""):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #555;")
    return lab


def geometry_rings(geom) -> list:
    """All rings (outer and holes, all parts) of a polygon geometry as [[x, y], ...]."""
    if geom is None or geom.isEmpty():
        return []
    polys = geom.asMultiPolygon() if geom.isMultipart() else [geom.asPolygon()]
    return [[[p.x(), p.y()] for p in ring] for poly in polys for ring in poly if len(ring) >= 3]


# ===================================================================== dock
class CorrSurfDock(QgsDockWidget):
    def __init__(self, iface, parent=None):
        super().__init__("CorrSurf", parent)
        self.setObjectName("CorrSurfDock")
        self.iface = iface
        self.canvas = iface.mapCanvas()
        self.project = Project()  # main-thread copy: point inspector and live filters
        self.result_layers = None
        self.task = None
        self.aoi_geom = None  # drawn area (QgsGeometry) ...
        self.aoi_crs = None  # ... and its CRS
        self._loading = False
        self._gpu_status = ""
        self._tool = None
        self._marker = None
        self.aoi_band = make_band(self.canvas, fill_alpha=0, dashed=True)

        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(300)
        self._filter_timer.timeout.connect(self.refresh_results)

        self._build_ui()
        self._restore_parameters()
        self.canvas.destinationCrsChanged.connect(self._show_aoi)
        self.canvas.destinationCrsChanged.connect(self.coreg.show_area)
        self.canvas.mapToolSet.connect(self._on_map_tool_set)
        self.on_layer_changed(1)
        self.on_layer_changed(2)
        self.on_dates_changed()
        self._check_environment()

    def _check_environment(self):
        """Report a broken Python environment (e.g. NumPy replaced by pip) once, clearly."""
        import numpy

        for name, why in M.IMPORT_PROBLEMS.items():
            self.log(f"Optional module {name} is not used: {why}. CorrSurf works without it.",
                     MSG_WARNING)
        if M.quiet_import("osgeo.gdal_array") is not None:
            return
        why = M.IMPORT_PROBLEMS.get("osgeo.gdal_array", "unknown reason")
        msg = f"GDAL's NumPy support (osgeo.gdal_array) can't be loaded: {why}."
        if int(numpy.__version__.split(".")[0]) >= 2:
            msg += ("\nThis breaks CorrSurf and other raster tools of QGIS. To repair it, close "
                    "QGIS, open the OSGeo4W Shell as administrator and run:\n"
                    "  python -m pip uninstall -y cupy-cuda12x\n"
                    '  python -m pip install --force-reinstall --no-deps "numpy<2"\n'
                    "then start QGIS again.")
        self.log(msg, MSG_CRITICAL)
        self.bar(f"QGIS can't use NumPy {numpy.__version__} with its GDAL, so rasters can't be "
                 "read. See View > Panels > Log Messages > CorrSurf for the fix.", MSG_CRITICAL, 0)

    # ============================================================ building
    def _image_group(self, k: int):
        g = QGroupBox(f"Image {k} ({'earlier' if k == 1 else 'later'})")
        form = QFormLayout(g)
        layer = QgsMapLayerComboBox()
        layer.setFilters(RASTER_FILTER)
        layer.setAllowEmptyLayer(True)
        layer.setLayer(None)
        layer.setToolTip("File-based raster layer (GeoTIFF or any GDAL format)")
        band = QgsRasterBandComboBox()
        date = QDateEdit()
        date.setCalendarPopup(True)
        date.setDisplayFormat("yyyy-MM-dd")
        date.setDate(QDate(2020, 1, 1))
        info = _info_label()
        form.addRow("Layer", layer)
        form.addRow("Band", band)
        form.addRow("Date", date)
        form.addRow(info)
        layer.layerChanged.connect(lambda _lyr: self.on_layer_changed(k))
        band.bandChanged.connect(lambda _b: self.on_band_changed(k))
        date.dateChanged.connect(lambda _d: self.on_dates_changed())
        return g, dict(layer=layer, band=band, date=date, info=info)

    def _build_ui(self):
        tabs = QTabWidget()

        # ---------------------------------------------------------- Input
        t_in = QWidget()
        v = QVBoxLayout(t_in)
        g1, self.w1 = self._image_group(1)
        g2, self.w2 = self._image_group(2)
        v.addWidget(g1)
        v.addWidget(g2)
        self.chk_dates = QCheckBox("Use dates (velocity in m/yr)")
        self.chk_dates.toggled.connect(lambda _c: self.on_dates_changed())
        v.addWidget(self.chk_dates)
        self.lbl_pair = _info_label()
        v.addWidget(self.lbl_pair)

        g_aoi = QGroupBox("Area of interest")
        fa = QFormLayout(g_aoi)
        self.cmb_aoi = _combo([("none", "Whole image 1"), ("drawn", "Drawn on the map"),
                               ("layer", "Polygon layer")])
        self.cmb_aoi.currentIndexChanged.connect(lambda _i: self.on_aoi_changed())
        fa.addRow("Area", self.cmb_aoi)
        row = QHBoxLayout()
        self.btn_poly = QPushButton("Draw polygon")
        self.btn_poly.setToolTip("Left click: add vertex; right click / Enter: close; "
                                 "Backspace: undo; Esc: cancel")
        self.btn_rect = QPushButton("Draw rectangle")
        self.btn_clear = QPushButton("Clear")
        self.btn_poly.clicked.connect(lambda: self.start_drawing("polygon"))
        self.btn_rect.clicked.connect(lambda: self.start_drawing("rectangle"))
        self.btn_clear.clicked.connect(self.clear_aoi)
        for b in (self.btn_poly, self.btn_rect, self.btn_clear):
            row.addWidget(b)
        fa.addRow(row)
        self.cmb_aoi_layer = QgsMapLayerComboBox()
        self.cmb_aoi_layer.setFilters(POLYGON_FILTER)
        self.cmb_aoi_layer.layerChanged.connect(lambda _l: self.on_aoi_changed())
        self.chk_aoi_selected = QCheckBox("Selected features only")
        self.chk_aoi_selected.toggled.connect(lambda _c: self.on_aoi_changed())
        fa.addRow("Polygon layer", self.cmb_aoi_layer)
        fa.addRow(self.chk_aoi_selected)
        v.addWidget(g_aoi)
        v.addStretch(1)
        tabs.addTab(t_in, "Input")
        self.tab_input = t_in

        # ------------------------------------------------- Co-registration
        self.coreg = CoregPanel(self)
        tabs.addTab(self.coreg, "Co-registration")

        # -------------------------------------------------------- Matching
        t_m = QWidget()
        form = QFormLayout(t_m)
        self.cmb_method = _combo(list(M.METHODS.items()),
                                 "NCC: classic; OC: robust to illumination/shadow; "
                                 "PC: fast frequency method, one window")
        self.cmb_method.currentIndexChanged.connect(lambda _i: self.on_method_changed())
        self.sp_block = _spin(3, 1001, 31, 2, " px", tip="Reference block (template) size")
        self.sp_search = _spin(8, 2001, 81, 2, " px",
                               tip="Search window; for PC the only window")
        self.sp_grid = _spin(1, 10000, 20, 1, " px", tip="Distance between grid points")
        self.cmb_subpix = _combo(list(M.SUBPIXEL_METHODS.items()),
                                 "How the correlation peak is located below one pixel. Curve fits "
                                 "work on the correlation surface; bi-cubic intensity interpolation "
                                 "resamples the image chips to 1/k pixel and correlates again "
                                 "(Debella-Gilo & Kaab 2011)")
        self.sp_upsample = _spin(2, 32, M.DEFAULT_UPSAMPLE, 1, " x",
                                 tip="Interpolation factor k: precision 1/k pixel. CIAS uses about 10; "
                                     "Debella-Gilo & Kaab (2011) found little gain beyond 16. "
                                     "Time grows roughly with k squared.")
        self.cmb_subpix.currentIndexChanged.connect(lambda _i: self._subpixel_changed())
        self.sp_upsample.valueChanged.connect(lambda _v: self.update_info())
        self.cmb_prefilter = _combo([("none", "None"), ("highpass", "High-pass (Gaussian)")],
                                    "High-pass often improves NCC")
        self.sp_sigma = _dspin(0.5, 100, 5.0, 0.5, 1, " px", tip="High-pass Gaussian sigma")
        self.cmb_compute = _combo(
            [("cpu", "CPU (several cores)"), ("gpu", "GPU (NVIDIA CUDA)")],
            "Where the grid is matched. The GPU needs an NVIDIA graphics card and the CuPy "
            "package; if it can't be used, the CPU is used automatically.")
        self.cmb_compute.currentIndexChanged.connect(lambda _i: self._compute_changed())
        self.sp_workers = _spin(0, 256, 0, special=f"auto ({_parallel.default_workers()})",
                                tip="Number of CPU processes matching in parallel. auto = all "
                                    "logical cores but two; 1 = one core in the QGIS process. "
                                    "The processes start with the first large run (a few seconds) "
                                    "and stay ready until QGIS closes.")
        self.lbl_gpu = _info_label()
        self.lbl_gpu.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.btn_gpu_test = QPushButton("Test GPU")
        self.btn_gpu_test.setToolTip("Match a synthetic image on the GPU and on one CPU core with "
                                     "the current settings, compare the results and the speed")
        self.btn_gpu_test.clicked.connect(self.test_gpu)
        self.gpu_task = None
        for w in (self.sp_block, self.sp_search, self.sp_grid):
            w.valueChanged.connect(lambda _v: self.update_info())
        form.addRow("Method", self.cmb_method)
        form.addRow("Reference block", self.sp_block)
        form.addRow("Search window", self.sp_search)
        form.addRow("Grid spacing", self.sp_grid)
        form.addRow("Sub-pixel", self.cmb_subpix)
        form.addRow("Interpolation factor", self.sp_upsample)
        hp = QHBoxLayout()
        hp.addWidget(self.cmb_prefilter, 1)
        hp.addWidget(self.sp_sigma)
        form.addRow("Pre-filter", hp)
        form.addRow("Compute on", self.cmb_compute)
        form.addRow("CPU processes", self.sp_workers)
        hg = QHBoxLayout()
        hg.addWidget(self.lbl_gpu, 1)
        hg.addWidget(self.btn_gpu_test)
        form.addRow(hg)
        self.chk_back = QCheckBox("Back-matching check (image 2 \u2192 image 1)")
        self.chk_back.setToolTip("Match every point again from the found position back to image 1 "
                                 "and reject it if it does not return to its start. Doubles the "
                                 "matching time.")
        self.chk_back.toggled.connect(lambda _c: self.update_info())
        form.addRow(self.chk_back)
        self.lbl_geom = _info_label()
        form.addRow(self.lbl_geom)
        tabs.addTab(t_m, "Matching")
        self.tab_match = t_m

        # --------------------------------------------------------- Filters
        t_f = QWidget()
        form = QFormLayout(t_f)
        self.sp_minpeak = _dspin(-1, 1, 0.6, 0.05, 2, tip="Minimum correlation peak")
        self.sp_ratio = _dspin(1.0, 50, 1.0, 0.1, 2, special="off",
                               tip="Minimum ratio of highest to second-highest peak")
        self.sp_mindisp = _dspin(0, 100000, 0, 0.1, 2, " px", special="off",
                                 tip="Reject smaller displacements, e.g. stable ground or "
                                     "movements below the noise level")
        self.sp_maxdisp = _dspin(0, 100000, 0, 1, 1, " px", special="off",
                                 tip="Reject larger displacements")
        self.chk_azimuth = QCheckBox("Azimuth range")
        self.chk_azimuth.setToolTip("Keep only vectors that point in this direction (azimuth in degrees, "
                                    "clockwise from grid north). A range such as 300° to 60° "
                                    "passes through north.")
        self.sp_azmin = _dspin(0, 360, 0, 5, 0, "°", tip="Start of the azimuth range (clockwise to the end)")
        self.sp_azmax = _dspin(0, 360, 360, 5, 0, "°", tip="End of the azimuth range")
        az_row = QHBoxLayout()
        az_row.addWidget(self.sp_azmin)
        az_row.addWidget(QLabel("to"))
        az_row.addWidget(self.sp_azmax)
        self.chk_azimuth.toggled.connect(self._azimuth_enabled)
        self._azimuth_enabled(False)
        self.chk_median = QCheckBox("Neighbourhood median test")
        self.chk_median.setChecked(True)
        self.cmb_medwin = _combo([(3, "3 x 3"), (5, "5 x 5"), (7, "7 x 7")])
        self.sp_medthr = _dspin(0.5, 50, 3.0, 0.5, 1, tip="Normalized residual threshold (2-4)")
        form.addRow("Min. peak", self.sp_minpeak)
        form.addRow("Min. peak ratio", self.sp_ratio)
        form.addRow("Min. displacement", self.sp_mindisp)
        form.addRow("Max. displacement", self.sp_maxdisp)
        form.addRow(self.chk_azimuth, az_row)
        form.addRow(self.chk_median)
        form.addRow("Window", self.cmb_medwin)
        form.addRow("Threshold", self.sp_medthr)
        self.sp_backtol = _dspin(0, 100, 0.5, 0.1, 2, " px", special="off",
                                 tip="Maximum round-trip error of the back-matching check "
                                     "(needs 'Back-matching' in the Matching tab)")
        form.addRow("Max. back-match error", self.sp_backtol)
        for w in (self.sp_minpeak, self.sp_ratio, self.sp_mindisp, self.sp_maxdisp, self.sp_medthr,
                  self.sp_backtol):
            w.valueChanged.connect(lambda _v: self.on_filter_changed())
        self.chk_median.toggled.connect(lambda _c: self.on_filter_changed())
        self.chk_azimuth.toggled.connect(lambda _c: self.on_filter_changed())
        for w in (self.sp_azmin, self.sp_azmax):
            w.valueChanged.connect(lambda _v: self.on_filter_changed())
        self.cmb_medwin.currentIndexChanged.connect(lambda _i: self.on_filter_changed())
        self.lbl_filter = _info_label()
        form.addRow(self.lbl_filter)
        tabs.addTab(t_f, "Filters")

        # ------------------------------------------------- Display / export
        t_d = QWidget()
        form = QFormLayout(t_d)
        self.sp_arrow = _dspin(0, 1e6, 0, 1, 1, " x", special="auto",
                               tip="Arrow exaggeration (arrows = displacement x factor)")
        self.sp_vmax = _dspin(0, 1e6, 0, 1, 1, special="auto", tip="Upper end of the colour scale")
        self.cmb_cmap = _combo([(c, c) for c in colors.CMAPS])
        self.sp_classes = _spin(3, 20, 8, tip="Number of colour classes for the arrows")
        self.chk_raster = QCheckBox("Velocity / displacement raster")
        self.chk_raster.setChecked(True)
        self.chk_rejected = QCheckBox("Show rejected points")
        form.addRow("Arrow scale", self.sp_arrow)
        form.addRow("Colour max", self.sp_vmax)
        form.addRow("Colour ramp", self.cmb_cmap)
        form.addRow("Classes", self.sp_classes)
        form.addRow(self.chk_raster)
        form.addRow(self.chk_rejected)
        for w in (self.sp_arrow, self.sp_vmax, self.sp_classes):
            w.valueChanged.connect(lambda _v: self.on_display_changed())
        self.cmb_cmap.currentIndexChanged.connect(lambda _i: self.on_display_changed())
        self.chk_raster.toggled.connect(lambda _c: self.on_display_changed())
        self.chk_rejected.toggled.connect(lambda _c: self.on_display_changed())
        self.lbl_display = _info_label()
        form.addRow(self.lbl_display)
        self.out_dir = QgsFileWidget()
        self.out_dir.setStorageMode(DIRECTORY_MODE)
        self.out_dir.setDialogTitle("Folder for exported results")
        self.btn_export = QPushButton("Export results")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_results)
        form.addRow("Output folder", self.out_dir)
        form.addRow(self.btn_export)
        hb = QHBoxLayout()
        b_save = QPushButton("Save settings...")
        b_load = QPushButton("Load settings...")
        b_help = QPushButton("Help")
        b_save.clicked.connect(self.save_settings_dialog)
        b_load.clicked.connect(self.load_settings_dialog)
        b_help.clicked.connect(self.show_help)
        for b in (b_save, b_load, b_help):
            hb.addWidget(b)
        form.addRow(hb)
        tabs.addTab(t_d, "Display && export")
        self.tabs = tabs

        # ---------------------------------------------------------- Run box
        run = QWidget()
        rv = QVBoxLayout(run)
        rv.setContentsMargins(0, 0, 0, 0)
        hb = QHBoxLayout()
        self.btn_inspect = QPushButton("Inspect point")
        self.btn_inspect.setCheckable(True)
        self.btn_inspect.setToolTip("Click on the map to match one point with the current settings")
        self.btn_inspect.toggled.connect(self.set_inspect_mode)
        self.btn_run = QPushButton("Run matching")
        self.btn_run.setStyleSheet("font-weight: bold;")
        self.btn_run.clicked.connect(self.run_matching)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_run)
        hb.addWidget(self.btn_inspect)
        hb.addWidget(self.btn_run, 1)
        hb.addWidget(self.btn_cancel)
        rv.addLayout(hb)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        rv.addWidget(self.progress)
        self.lbl_summary = _info_label("No results yet.")
        rv.addWidget(self.lbl_summary)

        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(4, 4, 4, 4)
        tv.addWidget(tabs, 1)
        tv.addWidget(run)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(top)

        g_insp = QGroupBox("Point inspector")
        iv = QVBoxLayout(g_insp)
        iv.setContentsMargins(2, 2, 2, 2)
        self.inspector = InspectorWidget()
        iv.addWidget(self.inspector)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(scroll)
        split.addWidget(g_insp)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.setWidget(split)

    # ========================================================== messages
    def log(self, msg: str, level=MSG_INFO):
        QgsMessageLog.logMessage(msg, TAG, level)

    def bar(self, msg: str, level=MSG_INFO, duration: int = 6):
        self.iface.messageBar().pushMessage(TAG, msg, level=level, duration=duration)

    def fail(self, title: str, detail: str):
        self.log(f"{title}\n{detail}", MSG_CRITICAL)
        QMessageBox.critical(self, f"{TAG}: {title}", detail[-3000:])

    # =================================================== settings <-> UI
    def settings_from_ui(self) -> Settings:
        s = self.project.settings
        s.band1 = max(1, self.w1["band"].currentBand())
        s.band2 = max(1, self.w2["band"].currentBand())
        if self.chk_dates.isChecked():
            s.date1 = self.w1["date"].date().toString("yyyy-MM-dd")
            s.date2 = self.w2["date"].date().toString("yyyy-MM-dd")
        else:
            s.date1 = s.date2 = ""
        s.method = self.cmb_method.currentData()
        s.block_size = self.sp_block.value()
        s.search_size = self.sp_search.value()
        s.grid_spacing = self.sp_grid.value()
        s.subpixel = self.cmb_subpix.currentData()
        s.upsample = self.sp_upsample.value()
        s.prefilter = self.cmb_prefilter.currentData()
        s.highpass_sigma = self.sp_sigma.value()
        s.workers = self.sp_workers.value()
        s.compute = self.cmb_compute.currentData()
        s.min_peak = self.sp_minpeak.value()
        s.min_peak_ratio = self.sp_ratio.value()
        s.min_displacement_px = self.sp_mindisp.value()
        s.max_displacement_px = self.sp_maxdisp.value()
        s.azimuth_filter = self.chk_azimuth.isChecked()
        s.azimuth_min = self.sp_azmin.value()
        s.azimuth_max = self.sp_azmax.value()
        s.median_filter = self.chk_median.isChecked()
        s.median_window = self.cmb_medwin.currentData()
        s.median_threshold = self.sp_medthr.value()
        s.back_matching = self.chk_back.isChecked()
        s.back_tolerance = self.sp_backtol.value()
        self.coreg.to_settings(s)
        return s

    def parameters_to_ui(self, d: dict):
        """Set the matching/filter widgets from a settings dict (missing keys are skipped)."""
        self._loading = True
        try:
            if "method" in d:
                _set_combo(self.cmb_method, d["method"])
            for key, w in (("block_size", self.sp_block), ("search_size", self.sp_search),
                           ("grid_spacing", self.sp_grid), ("workers", self.sp_workers)):
                if key in d:
                    w.setValue(int(d[key]))
            for key, w in (("highpass_sigma", self.sp_sigma), ("min_peak", self.sp_minpeak),
                           ("min_peak_ratio", self.sp_ratio),
                           ("min_displacement_px", self.sp_mindisp),
                           ("max_displacement_px", self.sp_maxdisp),
                           ("azimuth_min", self.sp_azmin), ("azimuth_max", self.sp_azmax),
                           ("median_threshold", self.sp_medthr)):
                if key in d:
                    w.setValue(float(d[key]))
            if "subpixel" in d:
                _set_combo(self.cmb_subpix, d["subpixel"])
            if "upsample" in d:
                self.sp_upsample.setValue(int(d["upsample"]))
            if "prefilter" in d:
                _set_combo(self.cmb_prefilter, d["prefilter"])
            if "compute" in d:
                _set_combo(self.cmb_compute, d["compute"])
            if "median_window" in d:
                _set_combo(self.cmb_medwin, int(d["median_window"]))
            if "median_filter" in d:
                self.chk_median.setChecked(bool(d["median_filter"]))
            if "azimuth_filter" in d:
                self.chk_azimuth.setChecked(bool(d["azimuth_filter"]))
            if "back_matching" in d:
                self.chk_back.setChecked(bool(d["back_matching"]))
            if "back_tolerance" in d:
                self.sp_backtol.setValue(float(d["back_tolerance"]))
        finally:
            self._loading = False
        self.sp_block.setEnabled(self.cmb_method.currentData() != "PC")
        self._compute_changed()
        self._subpixel_changed()
        self.coreg.from_settings(d)
        self.update_info()

    def _restore_parameters(self):
        self.parameters_to_ui(Settings().to_dict())  # defaults first
        raw = QgsSettings().value(SETTINGS_KEY, "")
        if raw:
            with contextlib.suppress(Exception):  # corrupt settings are not worth an error
                import json

                self.parameters_to_ui(json.loads(raw))
        self.update_info()

    def _store_parameters(self):
        import json

        d = self.settings_from_ui().to_dict()
        QgsSettings().setValue(SETTINGS_KEY, json.dumps({k: d[k] for k in REMEMBER}))

    # ============================================================ images
    def _widgets(self, k):
        return self.w1 if k == 1 else self.w2

    def layer(self, k):
        return self._widgets(k)["layer"].currentLayer()

    def on_layer_changed(self, k: int):
        w = self._widgets(k)
        lyr = w["layer"].currentLayer()
        w["band"].setLayer(lyr)
        s = self.project.settings
        self.project.results = None
        if s.coreg_transform or getattr(self, "coreg", None) and self.coreg.result is not None:
            self.coreg.invalidate("Images changed: compute the co-registration again.")
        supported = lyr is not None and lyr.providerType() == "gdal"
        if not supported:
            if k == 1:
                s.image1 = ""
                if self.project.image1 is not None:
                    self.project.image1.close()
                self.project.image1 = None
            else:
                s.image2 = ""
                if self.project.image2 is not None:
                    self.project.image2.close()
                self.project.image2 = None
            w["info"].setText("" if lyr is None else
                              "Only file-based (GDAL) raster layers are supported.")
            self.update_info()
            return
        path = lyr.source()
        try:
            notes = self.project.open_image(k, path)
        except Exception as exc:
            w["info"].setText(f"Could not open: {exc}")
            self.log(traceback.format_exc(), MSG_WARNING)
            return
        img = self.project.image1 if k == 1 else self.project.image2
        w["info"].setText(img.describe())
        d = date_from_filename(lyr.name()) or date_from_filename(path)
        if d is not None:
            self._loading = True
            w["date"].setDate(QDate(d.year, d.month, d.day))
            self._loading = False
            if self.layer(1) is not None and self.layer(2) is not None and (
                    date_from_filename(self.layer(1).name()) or date_from_filename(self.layer(1).source())) and (
                    date_from_filename(self.layer(2).name()) or date_from_filename(self.layer(2).source())):
                self.chk_dates.setChecked(True)
        self.lbl_pair.setText("\n".join(notes))
        self.on_band_changed(k)

    def on_band_changed(self, k: int):
        s = self.project.settings
        b = max(1, self._widgets(k)["band"].currentBand())
        if k == 1:
            s.band1 = b
        else:
            s.band2 = b
        self.update_info()

    def on_dates_changed(self):
        if self._loading:
            return
        for w in (self.w1, self.w2):
            w["date"].setEnabled(self.chk_dates.isChecked())
        s = self.settings_from_ui()
        dt = s.dt_years()
        if dt is not None and dt < 0:
            self.bar("Image 2 is older than image 1: displacements point backwards in time.",
                     MSG_WARNING)
        self.update_info()
        if self.project.results is not None:
            self._filter_timer.start()

    # =============================================================== AOI
    def on_aoi_changed(self):
        mode = self.cmb_aoi.currentData()
        self.cmb_aoi_layer.setEnabled(mode == "layer")
        self.chk_aoi_selected.setEnabled(mode == "layer")
        self._show_aoi()
        self.update_info()

    def start_drawing(self, kind: str, callback=None):
        """Draw a polygon or rectangle; ``callback(geometry)`` (default: the AOI)."""
        self.btn_inspect.setChecked(False)
        tool = PolygonTool(self.canvas) if kind == "polygon" else RectangleTool(self.canvas)
        target = callback or self._on_drawn
        tool.finished.connect(lambda g: self._drawn(g, target))
        self._activate_tool(tool)
        self.bar("Polygon: left click adds vertices, right click closes." if kind == "polygon"
                 else "Drag a rectangle on the map.", MSG_INFO, 4)

    def _drawn(self, geom, target):
        # release the tool after its mouse event has finished
        QTimer.singleShot(0, self._release_tool)
        target(geom)

    def _on_drawn(self, geom):
        self.aoi_geom = geom
        self.aoi_crs = self.canvas.mapSettings().destinationCrs()
        _set_combo(self.cmb_aoi, "drawn")
        self.on_aoi_changed()

    def clear_aoi(self):
        self.aoi_geom = None
        _set_combo(self.cmb_aoi, "none")
        self.on_aoi_changed()

    def _show_aoi(self, *args):
        if self.aoi_band is None:
            return
        self.aoi_band.reset(GEOM_POLYGON)
        if self.cmb_aoi.currentData() != "drawn" or self.aoi_geom is None:
            return
        g = QgsGeometry(self.aoi_geom)
        dst = self.canvas.mapSettings().destinationCrs()
        if self.aoi_crs is not None and self.aoi_crs != dst:
            g.transform(QgsCoordinateTransform(self.aoi_crs, dst, QgsProject.instance()))
        self.aoi_band.setToGeometry(g, None)

    def aoi_rings(self) -> list:
        """AOI as rings in the CRS of image 1 (empty list = whole image)."""
        mode = self.cmb_aoi.currentData()
        lyr1 = self.layer(1)
        if mode == "none" or lyr1 is None:
            return []
        if mode == "drawn":
            if self.aoi_geom is None:
                raise ValueError("No area drawn yet. Use 'Draw polygon' or 'Draw rectangle'.")
            geom, crs = QgsGeometry(self.aoi_geom), self.aoi_crs
        else:
            poly = self.cmb_aoi_layer.currentLayer()
            if poly is None:
                raise ValueError("Choose a polygon layer for the area of interest.")
            return self.layer_rings(poly, self.chk_aoi_selected.isChecked(), lyr1.crs())
        dst = lyr1.crs()
        if crs is not None and crs != dst:
            geom.transform(QgsCoordinateTransform(crs, dst, QgsProject.instance()))
        rings = geometry_rings(geom)
        if not rings:
            raise ValueError("The area of interest is empty.")
        return rings

    @staticmethod
    def _features(layer, selected_only: bool):
        return layer.selectedFeatures() if selected_only else layer.getFeatures()

    def layer_rings(self, layer, selected_only: bool, dst_crs) -> list:
        """Union of the polygons of a layer as rings in ``dst_crs``."""
        geoms = [f.geometry() for f in self._features(layer, selected_only) if f.hasGeometry()]
        if not geoms:
            raise ValueError(f"Layer '{layer.name()}' has no (selected) features.")
        geom = QgsGeometry.unaryUnion(geoms)
        if layer.crs() != dst_crs:
            geom.transform(QgsCoordinateTransform(layer.crs(), dst_crs, QgsProject.instance()))
        rings = geometry_rings(geom)
        if not rings:
            raise ValueError(f"Layer '{layer.name()}' contains no polygons.")
        return rings

    def layer_points(self, layer, selected_only: bool, dst_crs) -> list:
        """All points (multi-points split) of a layer as [[x, y], ...] in ``dst_crs``."""
        ct = None
        if layer.crs() != dst_crs:
            ct = QgsCoordinateTransform(layer.crs(), dst_crs, QgsProject.instance())
        out = []
        for f in self._features(layer, selected_only):
            if not f.hasGeometry():
                continue
            g = f.geometry()
            pts = g.asMultiPoint() if g.isMultipart() else [g.asPoint()]
            for p in pts:
                q = ct.transform(p) if ct is not None else p
                out.append([q.x(), q.y()])
        if not out:
            raise ValueError(f"Layer '{layer.name()}' has no (selected) points.")
        return out

    def points_layer(self, points, crs, name: str):
        """Add a temporary point layer (e.g. stable points restored from settings)."""
        from qgis.core import QgsFeature, QgsVectorLayer

        lyr = QgsVectorLayer("Point?field=id:integer", name, "memory")
        lyr.setCrs(crs)
        feats = []
        for i, (x, y) in enumerate(points):
            f = QgsFeature(lyr.fields())
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(float(x), float(y))))
            f.setAttributes([i + 1])
            feats.append(f)
        lyr.dataProvider().addFeatures(feats)
        lyr.updateExtents()
        QgsProject.instance().addMapLayer(lyr)
        return lyr

    # ======================================================== map tools
    def _activate_tool(self, tool):
        self._release_tool()
        self._tool = tool
        self.canvas.setMapTool(tool)

    def _release_tool(self):
        tool, self._tool = self._tool, None
        if tool is not None:
            if self.canvas.mapTool() is tool:
                try:
                    self.canvas.unsetMapTool(tool)  # QGIS 3
                except TypeError:
                    self.canvas.unsetMapTool()  # QGIS 4: no argument
            rb = getattr(tool, "rb", None)
            dispose(self.canvas, rb)

    def _on_map_tool_set(self, new_tool, old_tool=None):
        if self._tool is not None and new_tool is not self._tool:
            was_inspect = isinstance(self._tool, QgsMapToolEmitPoint)
            tool, self._tool = self._tool, None
            dispose(self.canvas, getattr(tool, "rb", None))
            if was_inspect and self.btn_inspect.isChecked():
                self.btn_inspect.setChecked(False)

    def set_inspect_mode(self, on: bool):
        if on:
            tool = QgsMapToolEmitPoint(self.canvas)
            tool.canvasClicked.connect(self._on_inspect_click)
            self._activate_tool(tool)
        elif isinstance(self._tool, QgsMapToolEmitPoint):
            self._release_tool()

    def _on_inspect_click(self, point, button=None):
        if not self.project.ready():
            self.bar("Choose image 1 and image 2 first.", MSG_WARNING)
            return
        s = self.settings_from_ui()
        try:
            M.validate_sizes(s.method, s.block_size, s.search_size)
            pt = QgsPointXY(point)
            src = self.canvas.mapSettings().destinationCrs()
            dst = self.layer(1).crs()
            if src != dst:
                pt = QgsCoordinateTransform(src, dst, QgsProject.instance()).transform(pt)
            info = self.project.test_point(pt.x(), pt.y())
        except Exception as exc:
            self.fail("Inspect failed", f"{exc}\n\n{traceback.format_exc()}")
            return
        m = info["result"]
        lines = [f"x {info['x']:.1f}  y {info['y']:.1f}  (row {info['row']}, col {info['col']})"]
        if math.isfinite(m.dx):
            lines.append(f"dx {info['dx']:+.2f} px, dy {info['dy']:+.2f} px | peak {m.peak:.3f}, "
                         f"ratio {m.peak_ratio:.2f}")
            if info.get("coreg_applied"):
                lines.append(f"co-registered (raw dx {info['dx_raw']:+.2f}, dy {info['dy_raw']:+.2f} px; "
                             f"search window shifted dx {info['offset'][1]:+d}, dy {info['offset'][0]:+d} px)")
            if s.subpixel == "intensity" and s.method in M.INTENSITY_METHODS:
                lines.append(f"sub-pixel: bi-cubic intensity interpolation, 1/{s.upsample} px")
            be = info.get("back_error", float("nan"))
            if s.back_matching:
                lines.append("back-matching error: " + (f"{be:.3f} px" if math.isfinite(be) else
                             ("failed" if be == float("inf") else "not checked (image border)")))
            lines.append(f"East {info['east']:+.2f} m, North {info['north']:+.2f} m, "
                         f"|d| {info['displacement']:.2f} m, azimuth {info['azimuth']:.0f}°")
            if math.isfinite(info["velocity"]):
                lines.append(f"Velocity {info['velocity']:.2f} m/yr")
            why = []
            if m.flag != M.OK:
                why.append(M.FLAG_NAMES[m.flag])
            if m.peak < s.min_peak:
                why.append("below min. peak")
            if s.min_peak_ratio > 1 and m.peak_ratio < s.min_peak_ratio:
                why.append("below min. peak ratio")
            d_px = math.hypot(info["dx"], info["dy"])
            if 0 < s.max_displacement_px < d_px:
                why.append("above max. displacement")
            if d_px < s.min_displacement_px:
                why.append("below min. displacement")
            elif s.azimuth_filter and not azimuth_in_range(info["azimuth"], s.azimuth_min, s.azimuth_max):
                why.append("outside azimuth range")
            be = info.get("back_error", float("nan"))
            if s.back_matching and s.back_tolerance > 0 and be > s.back_tolerance:
                why.append("back-matching mismatch")
            lines.append("Would be rejected: " + ", ".join(why) if why else "Passes the point filters.")
        else:
            lines.append(M.FLAG_NAMES[m.flag])
        self.inspector.show_result(info, s.method, "\n".join(lines))
        if self._marker is None:
            self._marker = QgsVertexMarker(self.canvas)
            self._marker.setIconType(ICON_CROSS)
            self._marker.setColor(AOI_COLOR)
            self._marker.setIconSize(14)
            self._marker.setPenWidth(2)
        self._marker.setCenter(QgsPointXY(point))

    # ============================================================== info
    def on_method_changed(self):
        if self._loading:
            return
        method = self.cmb_method.currentData()
        self.sp_block.setEnabled(method != "PC")
        self._subpixel_changed()
        self._loading = True
        self.sp_minpeak.setValue(DEFAULT_MIN_PEAK[method])
        self._loading = False
        self.update_info()

    def _subpixel_changed(self):
        intensity = self.cmb_subpix.currentData() == "intensity"
        self.sp_upsample.setEnabled(intensity and self.cmb_method.currentData() in M.INTENSITY_METHODS)
        self.update_info()

    # ========================================================= compute
    def _compute_changed(self):
        gpu_on = self.cmb_compute.currentData() == "gpu"
        self.lbl_gpu.setVisible(gpu_on)
        self.btn_gpu_test.setVisible(gpu_on)
        if gpu_on and self.gpu_task is None and not self._gpu_status:
            self.lbl_gpu.setText(self.gpu_status_text())
        if not self._loading:
            self.update_info()

    @staticmethod
    def gpu_status_text() -> str:
        """Short GPU status without importing CuPy (that takes a moment)."""
        if not _gpu.installed():
            return "CuPy is not installed, so the CPU will be used. " + _gpu.install_hint()
        return ("CuPy is installed. Click Test GPU to check the graphics card. The first use "
                "compiles GPU code, which can take a minute.")

    def test_gpu(self):
        if self.gpu_task is not None or self.task is not None:
            return
        s = self.settings_from_ui()
        args = dict(method=s.method, subpixel=s.subpixel, upsample=s.upsample,
                    block=s.block_size, search=s.search_size)
        _gpu.reset()  # try again (e.g. after installing missing libraries)
        self.btn_gpu_test.setEnabled(False)
        self.lbl_gpu.setText("Testing the GPU... The first use compiles GPU code, which can take "
                             "a minute.")
        self.gpu_task = CallTask("CorrSurf: GPU test", lambda: _gpu.self_test(4000, **args),
                                 self._on_gpu_test_done)
        QgsApplication.taskManager().addTask(self.gpu_task)

    def _on_gpu_test_done(self, task):
        self.gpu_task = None
        self.btn_gpu_test.setEnabled(True)
        if task.results is None:
            err = (task.error or "unknown error").strip()
            notes = "\n".join(_gpu.CUDA_NOTES)
            self.log(f"GPU test failed:\n{err}" + (f"\nCUDA set-up:\n{notes}" if notes else ""),
                     MSG_WARNING)
            last = err.splitlines()[-1] if err else "unknown error"
            last = last.replace("RuntimeError: GPU not available: ", "")
            txt = f"GPU test failed ({last}); the CPU will be used."
            if not _gpu.installed() or "not installed" in last:
                txt += " " + _gpu.install_hint()
            elif _gpu.cuda_hint(last):
                txt += " " + _gpu.cuda_hint(last)
            else:
                txt += " Details are in the CorrSurf log."
            self._gpu_status = txt
            self.lbl_gpu.setText(txt)
            return
        r = task.results
        self._gpu_status = self.gpu_test_text(r, _parallel.resolve_workers(self.sp_workers.value()))
        self.lbl_gpu.setText(self._gpu_status)
        self.log("GPU test: " + ", ".join(f"{k}={v}" for k, v in r.items())
                 + ("\nCUDA set-up: " + "; ".join(_gpu.CUDA_NOTES) if _gpu.CUDA_NOTES else ""))

    @staticmethod
    def gpu_test_text(r: dict, workers: int) -> str:
        diff = max(r["max_dx_diff"], r["max_dy_diff"])
        agree = "results agree with the CPU" if (r["flags_agree"] > 0.99 and not diff > 0.01) else (
            f"WARNING: results differ from the CPU (flags agree {100 * r['flags_agree']:.1f} %, "
            f"max. difference {diff:.3g} px)")
        cpu_all = 0.7 * workers * r["cpu_points_per_s_one_core"]  # E-cores, memory: not linear
        faster = ("the GPU is" if r["gpu_points_per_s"] > cpu_all
                  else "one CPU core is" if workers <= 1 else f"{workers} CPU processes are")
        return (f"\u2713 {r['device']}: {r['gpu_points_per_s']:,.0f} points/s; one CPU core "
                f"{r['cpu_points_per_s_one_core']:,.0f} points/s; {agree}. For these settings "
                f"{faster} likely faster.")

    def update_info(self):
        if self._loading:
            return
        s = self.settings_from_ui()
        img = self.project.image1
        res_m = img.transform.res[0] if img is not None else None
        dt = s.dt_years()
        if s.method == "PC":
            maxd = s.search_size // 4
            txt = f"Window {s.search_size} px; reliable up to about ±{maxd} px"
        else:
            maxd = (s.search_size - s.block_size) // 2
            txt = f"Largest detectable displacement ±{maxd} px"
        if res_m:
            txt += f" = {maxd * res_m:g} m"
            if dt:
                txt += f" ({maxd * res_m / abs(dt):.3g} m/yr)"
            txt += f".\nGrid spacing {s.grid_spacing * res_m:g} m."
        try:
            M.validate_sizes(s.method, s.block_size, s.search_size)
        except ValueError as exc:
            txt += f"\n⚠ {exc}"
        if img is not None:
            approx = math.ceil(img.height / s.grid_spacing) * math.ceil(img.width / s.grid_spacing)
            if approx > 3_000_000:
                txt += f"\nUp to {approx:,} grid points: consider a larger spacing."
            else:
                try:
                    s.aoi = self.aoi_rings()
                    _, _, inside = self.project.grid_points()
                    if inside.any():
                        txt += f"\n{int(inside.sum()):,} grid points in the area."
                    else:
                        txt += f"\n⚠ {self.project.aoi_problem()}"
                except Exception as exc:
                    txt += f"\n⚠ {exc}"
        if s.subpixel == "intensity":
            if s.method in M.INTENSITY_METHODS:
                txt += (f"\nSub-pixel: bi-cubic intensity interpolation to 1/{s.upsample} px "
                        "(slower than a curve fit).")
            else:
                txt += ("\nIntensity interpolation is not used with phase correlation; "
                        "a Gaussian fit is used instead.")
        if s.back_matching:
            txt += "\nBack-matching on: matching takes about twice as long."
        if s.coreg_enabled:
            t = s.coreg_transform
            txt += (f"\nCo-registration applied ({t.get('model', '')}, shift "
                    f"{t.get('tx', 0):+.3f} / {t.get('ty', 0):+.3f} m).")
        self.lbl_geom.setText(txt)
        parts = []
        for label, px in (("Min.", s.min_displacement_px), ("Max.", s.max_displacement_px)):
            if res_m and px > 0:
                t = f"{label} displacement = {px * res_m:g} m"
                if dt:
                    t += f" ({px * res_m / abs(dt):.3g} m/yr)"
                parts.append(t)
        if s.azimuth_filter:
            wrap = " (through north)" if s.azimuth_min % 360 > s.azimuth_max % 360 else ""
            parts.append(f"Azimuth {s.azimuth_min:g}° to {s.azimuth_max:g}°{wrap}")
        ftxt = "\n".join(parts)
        self.lbl_filter.setText(ftxt)

    # =============================================================== run
    def run_matching(self):
        if self.task is not None:
            return
        if self.gpu_task is not None:
            self.bar("Wait until the GPU test has finished.", MSG_WARNING)
            return
        if not self.project.ready():
            QMessageBox.information(self, TAG, "Choose image 1 and image 2 first.")
            return
        s = self.settings_from_ui()
        try:
            M.validate_sizes(s.method, s.block_size, s.search_size)
            s.aoi = self.aoi_rings()
            _, _, inside = self.project.grid_points()
            if not inside.any():
                raise ValueError(self.project.aoi_problem())
        except ValueError as exc:
            QMessageBox.warning(self, TAG, str(exc))
            return
        if self.coreg.chk_apply.isChecked() and not s.coreg_transform:
            QMessageBox.warning(self, TAG, "Compute the co-registration first, or switch it off.")
            return
        self._store_parameters()
        snapshot = Settings.from_dict(s.to_dict())
        self.log(f"Run {snapshot.method}: block {snapshot.block_size}, search "
                 f"{snapshot.search_size}, grid {snapshot.grid_spacing} px, "
                 f"{int(inside.sum())} points, back-matching {snapshot.back_matching}, "
                 f"co-registration {snapshot.coreg_enabled}.")
        self.start_task(snapshot, self._on_task_done)

    def start_task(self, settings, on_done, job: str = "run"):
        """Run matching or co-registration in the QGIS task manager."""
        if self.task is not None:
            self.bar(f"{TAG} is already running.", MSG_WARNING)
            return
        if self.gpu_task is not None:
            self.bar("Wait until the GPU test has finished.", MSG_WARNING)
            return

        def done(task):
            self.task = None
            self._set_running(False)
            self.progress.setValue(100 if task.results is not None else 0)
            on_done(task)

        self._set_running(True)
        self.task = MatchTask(settings, done, job)
        self.task.progressChanged.connect(self._on_progress)
        QgsApplication.taskManager().addTask(self.task)

    def cancel_run(self):
        if self.task is not None:
            self.task.cancel()
            self.btn_cancel.setEnabled(False)

    def _set_running(self, running: bool):
        self.btn_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        for w in (self.tab_input, self.coreg, self.tab_match):
            w.setEnabled(not running)
        if running:
            self.progress.setValue(0)

    def _on_progress(self, value):
        self.progress.setValue(int(value))

    def _on_task_done(self, task):
        if task.results is not None:
            self.progress.setValue(100)
            res = task.results
            self.project.results = res
            lyr1 = self.layer(1)
            stamp = _dt.datetime.now().strftime("%H:%M:%S")
            name = f"{TAG} {res.settings.method} {stamp}"
            crs = lyr1.crs() if lyr1 is not None else QgsProject.instance().crs()
            self.result_layers = ResultLayers(name, crs, self.project.image1)
            self.btn_export.setEnabled(True)
            self.refresh_results()
            self.bar(res.summary().splitlines()[0], MSG_SUCCESS, 8)
            if res.notes:
                self.log("Computed with: " + "; ".join(res.notes))
                if any("GPU fail" in n or "GPU not" in n or "unavailable" in n for n in res.notes):
                    self.bar("; ".join(res.notes), MSG_WARNING, 10)
        elif task.cancelled and task.error is None:
            self.progress.setValue(0)
            self.bar("Matching cancelled.", MSG_INFO)
        else:
            self.progress.setValue(0)
            self.fail("Matching failed", task.error or "Unknown error")

    # ===================================================== live updates
    def _azimuth_enabled(self, on):
        self.sp_azmin.setEnabled(bool(on))
        self.sp_azmax.setEnabled(bool(on))

    def on_filter_changed(self):
        if self._loading:
            return
        self.update_info()
        if self.project.results is not None:
            self._filter_timer.start()

    def on_display_changed(self):
        if self.project.results is not None and not self._loading:
            self._filter_timer.start()

    def layer_options(self) -> LayerOptions:
        return LayerOptions(arrow_scale=self.sp_arrow.value(), vmax=self.sp_vmax.value(),
                            cmap=self.cmb_cmap.currentData(), classes=self.sp_classes.value(),
                            show_rejected=self.chk_rejected.isChecked(),
                            raster=self.chk_raster.isChecked())

    def refresh_results(self):
        """Re-apply filters and dates, then rebuild the result layers."""
        res = self.project.results
        if res is None or self.result_layers is None:
            return
        self.settings_from_ui()
        self.project.refilter()
        try:
            used = self.result_layers.update(res, self.layer_options())
        except Exception as exc:
            self.fail("Updating the result layers failed", f"{exc}\n\n{traceback.format_exc()}")
            return
        self.lbl_summary.setText(res.summary())
        self.lbl_display.setText(f"Arrows exaggerated {used['scale']:.3g} x; colours 0 to "
                                 f"{used['vmax']:.3g} ({used['label']}).")

    # ============================================================ export
    def export_results(self):
        res = self.project.results
        if res is None:
            return
        folder = self.out_dir.filePath()
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Folder for exported results")
            if not folder:
                return
            self.out_dir.setFilePath(folder)
        self.settings_from_ui()
        base = os.path.splitext(os.path.basename(self.project.settings.image1))[0] or "corrsurf"
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(folder, f"{base}_{res.settings.method.lower()}_{stamp}")
        try:
            files = export_all(res, prefix, self.project.image1)
        except Exception as exc:
            self.fail("Export failed", f"{exc}\n\n{traceback.format_exc()}")
            return
        self.log("Exported:\n" + "\n".join(files))
        self.bar(f"Exported {len(files)} files to {folder}", MSG_SUCCESS, 8)

    # ========================================================= settings
    def save_settings_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, f"Save {TAG} settings",
                                              "corrsurf_settings.json", "JSON (*.json)")
        if not path:
            return
        s = Settings.from_dict(self.settings_from_ui().to_dict())
        try:
            s.aoi = self.aoi_rings()
        except ValueError:
            s.aoi = []
        if self.layer(1) is not None:
            try:
                self.coreg.resolve(s, self.layer(1).crs())
            except ValueError:
                pass
        s.save(path)
        self.bar(f"Settings saved to {path}", MSG_SUCCESS, 4)

    def load_settings_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, f"Load {TAG} settings", "", "JSON (*.json)")
        if path:
            self.load_settings(path)

    def _find_or_add_layer(self, path: str):
        norm = os.path.normcase(os.path.abspath(path))
        for lyr in QgsProject.instance().mapLayers().values():
            if isinstance(lyr, QgsRasterLayer) and os.path.normcase(os.path.abspath(lyr.source())) == norm:
                return lyr
        if not os.path.exists(path):
            return None
        lyr = QgsRasterLayer(path, os.path.splitext(os.path.basename(path))[0])
        if not lyr.isValid():
            return None
        QgsProject.instance().addMapLayer(lyr)
        return lyr

    def load_settings(self, path: str):
        try:
            s = Settings.load(path)
        except Exception as exc:
            self.fail("Could not read settings", str(exc))
            return
        missing = []
        for k, p in ((1, s.image1), (2, s.image2)):
            if not p:
                continue
            lyr = self._find_or_add_layer(p)
            if lyr is None:
                missing.append(p)
                continue
            self._widgets(k)["layer"].setLayer(lyr)
            self._widgets(k)["band"].setBand(s.band1 if k == 1 else s.band2)
        self.parameters_to_ui(s.to_dict())
        if s.date1 and s.date2:
            self._loading = True
            self.w1["date"].setDate(QDate.fromString(s.date1, "yyyy-MM-dd"))
            self.w2["date"].setDate(QDate.fromString(s.date2, "yyyy-MM-dd"))
            self._loading = False
            self.chk_dates.setChecked(True)
        if s.aoi and self.layer(1) is not None:
            from .engine.pipeline import aoi_rings

            polys = [[[QgsPointXY(float(x), float(y)) for x, y in ring]] for ring in aoi_rings(s.aoi)]
            self.aoi_geom = QgsGeometry.fromMultiPolygonXY(polys)
            self.aoi_crs = self.layer(1).crs()
            _set_combo(self.cmb_aoi, "drawn")
        self.on_aoi_changed()
        self.on_dates_changed()
        self.coreg.restore(s, self.layer(1).crs() if self.layer(1) is not None else None)
        self.update_info()
        if missing:
            QMessageBox.warning(self, TAG, "Could not find:\n" + "\n".join(missing))
        self.bar(f"Settings loaded from {path}", MSG_INFO, 4)

    def show_help(self):
        QMessageBox.information(self, f"{TAG} {__version__}", GUIDE)

    # ========================================================== cleanup
    def cleanup(self):
        """Called by the plugin on unload."""
        with contextlib.suppress(Exception):
            self._store_parameters()
        for t in (self.task, self.gpu_task):  # their results must not reach this dock any more
            if t is not None:
                t.on_done = lambda _t: None
                t.cancel()
        self.task = self.gpu_task = None
        with contextlib.suppress(Exception):
            _parallel.shutdown()  # stop the worker processes
        self._filter_timer.stop()
        self.btn_inspect.setChecked(False)
        self._release_tool()
        with contextlib.suppress(Exception):
            self.canvas.destinationCrsChanged.disconnect(self._show_aoi)
            self.canvas.mapToolSet.disconnect(self._on_map_tool_set)
        with contextlib.suppress(Exception):
            self.canvas.destinationCrsChanged.disconnect(self.coreg.show_area)
        self.coreg.cleanup()
        dispose(self.canvas, self.aoi_band, self._marker)
        self.aoi_band = self._marker = None
        self.project.close()
