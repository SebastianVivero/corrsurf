"""
CorrSurf desktop application (PySide6 + matplotlib).

Workflow: load two GeoTIFFs -> (optionally) draw an area of interest ->
choose method and window sizes -> try single points with the inspector ->
run the grid -> tune the filters live -> export.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import threading
import time
import traceback

from PySide6.QtCore import QDate, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateEdit, QDockWidget, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QSplitter, QTabWidget, QToolBar, QVBoxLayout, QWidget,
)

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas  # noqa: E402
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.widgets import PolygonSelector, RectangleSelector  # noqa: E402

from .. import __version__  # noqa: E402
from .. import matching as M  # noqa: E402
from .. import parallel  # noqa: E402
from ..export import export_all  # noqa: E402
from ..pipeline import DEFAULT_MIN_PEAK, Project, RunCancelled, Settings, azimuth_in_range  # noqa: E402
from ..plotting import (  # noqa: E402
    AOI_COLOR, draw_aoi, draw_background, draw_inspector, draw_results, stretch_limits,
)
from ..raster import backend_available, date_from_filename  # noqa: E402

# set_aspect(adjustable="datalim") + restored zoom limits is intended; silence the notice.
logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)

APP_NAME = "CorrSurf"
TIF_FILTER = "GeoTIFF (*.tif *.tiff *.TIF *.TIFF);;All files (*)"

GUIDE = """
<h3>Quick guide</h3>
<ol>
<li><b>Images</b>: load the earlier image as <i>Image 1</i> and the later one as
<i>Image 2</i>. Dates are read from the file names when possible; set them to get
velocities in m/yr.</li>
<li><b>Area of interest</b> (optional): use <i>Draw polygon</i> (click the vertices, click
the first vertex again to close) or <i>Draw rectangle</i> (drag). Without an area the
whole image is processed.</li>
<li><b>Matching</b>: choose the method and window sizes. The reference block should
contain distinct features; the search window must cover the largest expected
displacement plus the block.</li>
<li><b>Inspect</b>: switch on <i>Inspect point</i> and click the map to test the settings
on single points. You see the reference block, the search window and the
correlation surface. A good match has one sharp peak.</li>
<li><b>Run</b> the grid. Then tune the <b>filters</b>: results update live without
re-running the matching.</li>
<li><b>Blink</b> flips between the two images to check movement by eye.</li>
<li><b>Export</b> writes CSV, GeoJSON points and vectors, a multi-band GeoTIFF grid and a
metadata file. <i>File &gt; Save settings</i> stores everything needed to re-run, also
from the command line (<code>python -m corrsurf.cli settings.json out/prefix</code>).</li>
</ol>
<p><b>Methods</b>: NCC is the classic image-space cross-correlation. Orientation
correlation (OC) matches gradient directions and tolerates illumination and
shadow changes. Phase correlation (PC) uses one window (the search size) and finds
shifts up to about a quarter of it reliably.</p>
"""


# ===================================================================== thread
class RunThread(QThread):
    progressed = Signal(int, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, project: Project, parent=None):
        super().__init__(parent)
        self.project = project
        self.cancel_event = threading.Event()
        self._last = 0.0

    def _progress(self, done, total):
        now = time.monotonic()
        if done >= total or now - self._last > 0.1:
            self._last = now
            self.progressed.emit(done, total)

    def run(self):
        try:
            res = self.project.run(progress=self._progress, cancel=self.cancel_event)
        except RunCancelled:
            self.failed.emit("Run cancelled.")
        except Exception as exc:  # report everything to the GUI
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")
        else:
            self.succeeded.emit(res)


# ================================================================= helpers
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


def _set_combo(w: QComboBox, data):
    i = w.findData(data)
    if i >= 0:
        w.setCurrentIndex(i)


def _info_label():
    lab = QLabel("")
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #666;")
    return lab


# ============================================================= main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__} - image correlation feature tracking")
        self.resize(1450, 920)
        self.project = Project()
        self._overviews: dict[int, tuple | None] = {1: None, 2: None}
        self._bg = None
        self._shown = 1
        self._selector = None
        self._marks = []
        self._thread: RunThread | None = None
        self._last_dir = os.getcwd()
        self._loading_ui = False

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(650)
        self._blink_timer.timeout.connect(self._blink_step)
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(250)
        self._filter_timer.timeout.connect(self.apply_filters_now)

        self._build_map()
        controls = self._build_controls()
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(controls)
        split.addWidget(self._map_widget)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([380, 1070])
        self.setCentralWidget(split)
        self._build_docks()
        self._build_menu()
        self.ui_from_settings(self.project.settings)
        self.redraw(keep_view=False)
        self.statusBar().showMessage("Load two GeoTIFFs to start (File > Open image 1 / 2).")
        if not (backend_available("rasterio") or backend_available("gdal")):
            self.log("Neither rasterio nor GDAL is installed: using the basic tifffile reader. "
                     "Images must already share the same pixel grid.")
        self.log(f"{APP_NAME} {__version__} ready.")

    # ----------------------------------------------------------- building
    def _build_map(self):
        self.fig = Figure(figsize=(8, 7))
        self.fig.set_facecolor("white")
        gs = self.fig.add_gridspec(1, 2, width_ratios=[40, 1], left=0.08, right=0.92,
                                   bottom=0.06, top=0.95, wspace=0.04)
        self.ax = self.fig.add_subplot(gs[0])
        self.cax = self.fig.add_subplot(gs[1])
        self.canvas = FigureCanvas(self.fig)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.navbar = NavigationToolbar2QT(self.canvas, self, coordinates=False)

        tools = QToolBar("Map tools")
        self.act_poly = QAction("Draw polygon", self)
        self.act_poly.setToolTip("Draw the area of interest: click vertices, click the first one to close")
        self.act_poly.triggered.connect(self.start_draw_polygon)
        self.act_rect = QAction("Draw rectangle", self)
        self.act_rect.setToolTip("Drag a rectangular area of interest")
        self.act_rect.triggered.connect(self.start_draw_rect)
        self.act_clear = QAction("Clear area", self)
        self.act_clear.setToolTip("Process the whole image")
        self.act_clear.triggered.connect(self.clear_aoi)
        self.act_inspect = QAction("Inspect point", self)
        self.act_inspect.setCheckable(True)
        self.act_inspect.setToolTip("Click on the map to match a single point with the current settings")
        self.act_inspect.toggled.connect(self.set_inspect_mode)
        self.act_blink = QAction("Blink", self)
        self.act_blink.setCheckable(True)
        self.act_blink.setShortcut(QKeySequence("B"))
        self.act_blink.setToolTip("Alternate between image 1 and image 2 (B)")
        self.act_blink.toggled.connect(self.toggle_blink)
        for a in (self.act_poly, self.act_rect, self.act_clear):
            tools.addAction(a)
        tools.addSeparator()
        tools.addAction(self.act_inspect)
        tools.addAction(self.act_blink)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addWidget(self.navbar)
        bar.addWidget(tools)
        bar.addStretch(1)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        self._map_widget = w

    def _image_group(self, k: int):
        g = QGroupBox(f"Image {k} - {'earlier' if k == 1 else 'later'}")
        form = QFormLayout(g)
        path = QLineEdit()
        path.setReadOnly(True)
        path.setPlaceholderText("no file")
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self.browse_image(k))
        row = QHBoxLayout()
        row.addWidget(path, 1)
        row.addWidget(btn)
        form.addRow("File", row)
        band = _spin(1, 1, 1, tip="Band used for matching (e.g. panchromatic, red or NIR)")
        band.valueChanged.connect(lambda _v: self.on_band_changed(k))
        form.addRow("Band", band)
        date = QDateEdit()
        date.setCalendarPopup(True)
        date.setDisplayFormat("yyyy-MM-dd")
        date.setDate(QDate(2020, 1, 1))
        date.dateChanged.connect(lambda _d: self.on_dates_changed())
        form.addRow("Date", date)
        info = _info_label()
        form.addRow(info)
        return g, dict(path=path, band=band, date=date, info=info)

    def _build_controls(self) -> QWidget:
        tabs = QTabWidget()

        # --- Images tab
        t_img = QWidget()
        v = QVBoxLayout(t_img)
        g1, self.w1 = self._image_group(1)
        g2, self.w2 = self._image_group(2)
        v.addWidget(g1)
        v.addWidget(g2)
        self.chk_dates = QCheckBox("Use dates (velocity in m/yr)")
        self.chk_dates.setToolTip("If off, results are displacements over the image interval")
        self.chk_dates.toggled.connect(lambda _c: self.on_dates_changed())
        v.addWidget(self.chk_dates)
        self.lbl_pair = _info_label()
        v.addWidget(self.lbl_pair)
        v.addStretch(1)
        tabs.addTab(t_img, "Images")

        # --- Matching tab
        t_m = QWidget()
        form = QFormLayout(t_m)
        self.cmb_method = _combo(list(M.METHODS.items()),
                                 "NCC: classic; OC: robust to illumination/shadow; "
                                 "PC: fast frequency method, one window size")
        self.cmb_method.currentIndexChanged.connect(lambda _i: self.on_method_changed())
        form.addRow("Method", self.cmb_method)
        self.sp_block = _spin(3, 1001, 31, 2, " px",
                              tip="Reference block (template) size. Larger = more robust, less detail.")
        self.sp_search = _spin(8, 2001, 81, 2, " px",
                               tip="Search window size. Must exceed the block by twice the largest "
                                   "expected displacement. For PC this is the only window.")
        self.sp_grid = _spin(1, 10000, 20, 1, " px", tip="Distance between grid points")
        for w in (self.sp_block, self.sp_search, self.sp_grid):
            w.valueChanged.connect(lambda _v: self.update_info())
        form.addRow("Reference block", self.sp_block)
        form.addRow("Search window", self.sp_search)
        form.addRow("Grid spacing", self.sp_grid)
        self.cmb_subpix = _combo(list(M.SUBPIXEL_METHODS.items()),
                                 "Peak interpolation for sub-pixel precision")
        form.addRow("Sub-pixel", self.cmb_subpix)
        self.cmb_prefilter = _combo([("none", "None"), ("highpass", "High-pass (Gaussian)")],
                                    "High-pass filtering removes broad brightness gradients "
                                    "and often improves NCC")
        self.sp_sigma = _dspin(0.5, 100, 5.0, 0.5, 1, " px", tip="Gaussian sigma of the high-pass filter")
        row = QHBoxLayout()
        row.addWidget(self.cmb_prefilter, 1)
        row.addWidget(self.sp_sigma)
        form.addRow("Pre-filter", row)
        self.cmb_compute = _combo([("cpu", "CPU (several cores)"), ("gpu", "GPU (NVIDIA CUDA)")],
                                  "Where the grid is matched. The GPU needs an NVIDIA card and the "
                                  "CuPy package; otherwise the CPU is used automatically.")
        self.sp_workers = _spin(0, 256, 0, special=f"auto ({parallel.default_workers()})",
                                tip="CPU processes matching in parallel (auto = all logical cores "
                                    "but two; 1 = one core)")
        form.addRow("Compute on", self.cmb_compute)
        form.addRow("CPU processes", self.sp_workers)
        self.lbl_geom = _info_label()
        form.addRow(self.lbl_geom)
        tabs.addTab(t_m, "Matching")

        # --- Filters tab
        t_f = QWidget()
        form = QFormLayout(t_f)
        self.sp_minpeak = _dspin(-1, 1, 0.6, 0.05, 2,
                                 tip="Minimum correlation peak (NCC/OC/PC values are not comparable)")
        self.sp_ratio = _dspin(1.0, 50, 1.0, 0.1, 2, special="off",
                               tip="Minimum ratio of highest to second-highest correlation peak")
        self.sp_mindisp = _dspin(0, 100000, 0, 0.1, 2, " px", special="off",
                                 tip="Reject smaller displacements, e.g. stable ground or "
                                     "movements below the noise level")
        self.sp_maxdisp = _dspin(0, 100000, 0, 1, 1, " px", special="off",
                                 tip="Reject displacements larger than this")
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
        self.chk_median.setToolTip("Normalized median test (Westerweel & Scarano 2005): rejects "
                                   "vectors that differ from their neighbours")
        self.cmb_medwin = _combo([(3, "3 x 3"), (5, "5 x 5"), (7, "7 x 7")], "Neighbourhood size")
        self.sp_medthr = _dspin(0.5, 50, 3.0, 0.5, 1, tip="Threshold of the normalized residual (2-4 typical)")
        form.addRow("Min. peak", self.sp_minpeak)
        form.addRow("Min. peak ratio", self.sp_ratio)
        form.addRow("Min. displacement", self.sp_mindisp)
        form.addRow("Max. displacement", self.sp_maxdisp)
        form.addRow(self.chk_azimuth, az_row)
        form.addRow(self.chk_median)
        form.addRow("Window", self.cmb_medwin)
        form.addRow("Threshold", self.sp_medthr)
        for w in (self.sp_minpeak, self.sp_ratio, self.sp_mindisp, self.sp_maxdisp, self.sp_medthr):
            w.valueChanged.connect(lambda _v: self.on_filter_changed())
        self.chk_median.toggled.connect(lambda _c: self.on_filter_changed())
        self.chk_azimuth.toggled.connect(lambda _c: self.on_filter_changed())
        for w in (self.sp_azmin, self.sp_azmax):
            w.valueChanged.connect(lambda _v: self.on_filter_changed())
        self.cmb_medwin.currentIndexChanged.connect(lambda _i: self.on_filter_changed())
        self.lbl_filter = _info_label()
        form.addRow(self.lbl_filter)
        tabs.addTab(t_f, "Filters")

        # --- Display tab
        t_d = QWidget()
        form = QFormLayout(t_d)
        self.cmb_bg = _combo([(1, "Image 1"), (2, "Image 2")])
        self.cmb_bg.currentIndexChanged.connect(lambda _i: self._show_background(self.cmb_bg.currentData()))
        self.cmb_mode = _combo([("vectors", "Vectors"), ("raster", "Magnitude raster"),
                                ("both", "Raster + vectors"), ("none", "Image only")])
        self.chk_rejected = QCheckBox("Show rejected points")
        self.sp_arrow = _dspin(0, 1e6, 0, 1, 1, special="auto", suffix=" x",
                               tip="Arrow exaggeration factor")
        self.sp_vmax = _dspin(0, 1e6, 0, 1, 1, special="auto", tip="Upper end of the colour scale")
        self.cmb_cmap = _combo([(c, c) for c in ("plasma", "viridis", "magma", "inferno",
                                                 "cividis", "turbo", "RdYlBu_r")])
        form.addRow("Background", self.cmb_bg)
        form.addRow("Show", self.cmb_mode)
        form.addRow(self.chk_rejected)
        form.addRow("Arrow scale", self.sp_arrow)
        form.addRow("Colour max", self.sp_vmax)
        form.addRow("Colour map", self.cmb_cmap)
        self.cmb_mode.currentIndexChanged.connect(lambda _i: self.redraw())
        self.chk_rejected.toggled.connect(lambda _c: self.redraw())
        self.sp_arrow.valueChanged.connect(lambda _v: self.redraw())
        self.sp_vmax.valueChanged.connect(lambda _v: self.redraw())
        self.cmb_cmap.currentIndexChanged.connect(lambda _i: self.redraw())
        self.lbl_display = _info_label()
        form.addRow(self.lbl_display)
        tabs.addTab(t_d, "Display")
        self.tabs = tabs

        # --- run box (always visible)
        run = QGroupBox("Run")
        rv = QVBoxLayout(run)
        hb = QHBoxLayout()
        self.btn_run = QPushButton("Run matching")
        self.btn_run.setStyleSheet("font-weight: bold; padding: 6px;")
        self.btn_run.clicked.connect(self.run_matching)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_run)
        hb.addWidget(self.btn_run, 1)
        hb.addWidget(self.btn_cancel)
        rv.addLayout(hb)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        rv.addWidget(self.progress)
        self.lbl_summary = QLabel("No results yet.")
        self.lbl_summary.setWordWrap(True)
        rv.addWidget(self.lbl_summary)
        self.btn_export = QPushButton("Export results...")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_results)
        rv.addWidget(self.btn_export)

        panel = QWidget()
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(4, 4, 4, 4)
        pv.addWidget(tabs, 1)
        pv.addWidget(run)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(340)
        return scroll

    def _build_docks(self):
        self.insp_fig = Figure(figsize=(4, 5))
        self.insp_canvas = FigureCanvas(self.insp_fig)
        self.insp_text = QLabel("Switch on 'Inspect point' and click the map.")
        self.insp_text.setWordWrap(True)
        self.insp_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(self.insp_canvas, 1)
        v.addWidget(self.insp_text)
        self.dock_insp = QDockWidget("Point inspector", self)
        self.dock_insp.setObjectName("inspector")
        self.dock_insp.setWidget(w)
        self.dock_insp.setMinimumWidth(320)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_insp)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.dock_log = QDockWidget("Log", self)
        self.dock_log.setObjectName("log")
        self.dock_log.setWidget(self.log_view)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_log)

    def _build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        for text, slot, key in (
            ("Open image &1...", lambda: self.browse_image(1), "Ctrl+1"),
            ("Open image &2...", lambda: self.browse_image(2), "Ctrl+2"),
            (None, None, None),
            ("&Load settings...", self.load_settings_dialog, "Ctrl+O"),
            ("&Save settings...", self.save_settings_dialog, "Ctrl+S"),
            (None, None, None),
            ("&Export results...", self.export_results, "Ctrl+E"),
            (None, None, None),
            ("&Quit", self.close, "Ctrl+Q"),
        ):
            if text is None:
                m.addSeparator()
                continue
            a = QAction(text, self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(slot)
            m.addAction(a)
        m = mb.addMenu("&Run")
        a = QAction("Run matching", self)
        a.setShortcut(QKeySequence("F5"))
        a.triggered.connect(self.run_matching)
        m.addAction(a)
        a = QAction("Re-apply filters", self)
        a.triggered.connect(self.apply_filters_now)
        m.addAction(a)
        m = mb.addMenu("&View")
        m.addAction(self.dock_insp.toggleViewAction())
        m.addAction(self.dock_log.toggleViewAction())
        a = QAction("Zoom to images", self)
        a.triggered.connect(lambda: self.redraw(keep_view=False))
        m.addAction(a)
        m = mb.addMenu("&Help")
        a = QAction("Quick guide", self)
        a.setShortcut(QKeySequence("F1"))
        a.triggered.connect(self.show_guide)
        m.addAction(a)
        a = QAction("About", self)
        a.triggered.connect(self.show_about)
        m.addAction(a)

    # ------------------------------------------------------------- logging
    def log(self, msg: str):
        self.log_view.appendPlainText(time.strftime("%H:%M:%S  ") + msg)

    def error(self, title: str, msg: str):
        self.log(f"ERROR: {title}: {msg.splitlines()[0] if msg else ''}")
        QMessageBox.critical(self, title, msg)

    # ---------------------------------------------------- settings <-> UI
    def settings_from_ui(self) -> Settings:
        s = self.project.settings
        s.band1 = self.w1["band"].value()
        s.band2 = self.w2["band"].value()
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
        return s

    def ui_from_settings(self, s: Settings):
        s = Settings.from_dict(s.to_dict())  # widgets write back into project.settings
        self._loading_ui = True
        try:
            for k, w in ((1, self.w1), (2, self.w2)):
                img = self.project.image1 if k == 1 else self.project.image2
                w["path"].setText(s.image1 if k == 1 else s.image2)
                w["band"].setMaximum(img.count if img is not None else 1)
                w["band"].setValue(s.band1 if k == 1 else s.band2)
            use_dates = bool(s.date1 and s.date2)
            self.chk_dates.setChecked(use_dates)
            for w, d in ((self.w1, s.date1), (self.w2, s.date2)):
                if d:
                    w["date"].setDate(QDate.fromString(d, "yyyy-MM-dd"))
                w["date"].setEnabled(use_dates)
            _set_combo(self.cmb_method, s.method)
            self.sp_block.setValue(s.block_size)
            self.sp_search.setValue(s.search_size)
            self.sp_grid.setValue(s.grid_spacing)
            _set_combo(self.cmb_subpix, s.subpixel)
            _set_combo(self.cmb_prefilter, s.prefilter)
            self.sp_sigma.setValue(s.highpass_sigma)
            self.sp_workers.setValue(s.workers)
            _set_combo(self.cmb_compute, s.compute)
            self.sp_minpeak.setValue(s.min_peak)
            self.sp_ratio.setValue(s.min_peak_ratio)
            self.sp_mindisp.setValue(s.min_displacement_px)
            self.sp_maxdisp.setValue(s.max_displacement_px)
            self.chk_azimuth.setChecked(s.azimuth_filter)
            self.sp_azmin.setValue(s.azimuth_min)
            self.sp_azmax.setValue(s.azimuth_max)
            self.chk_median.setChecked(s.median_filter)
            _set_combo(self.cmb_medwin, s.median_window)
            self.sp_medthr.setValue(s.median_threshold)
        finally:
            self._loading_ui = False
        self.sp_block.setEnabled(s.method != "PC")
        self.update_info()

    # -------------------------------------------------------------- images
    def browse_image(self, k: int):
        path, _ = QFileDialog.getOpenFileName(self, f"Open image {k}", self._last_dir, TIF_FILTER)
        if path:
            self._last_dir = os.path.dirname(path)
            self.open_image(k, path)

    def open_image(self, k: int, path: str):
        self.settings_from_ui()
        try:
            notes = self.project.open_image(k, path)
        except Exception as exc:
            self.error(f"Could not open image {k}", f"{path}\n\n{exc}")
            return
        img = self.project.image1 if k == 1 else self.project.image2
        w = self.w1 if k == 1 else self.w2
        self._loading_ui = True
        w["path"].setText(path)
        w["band"].setMaximum(img.count)
        w["band"].setValue(self.project.settings.band1 if k == 1 else self.project.settings.band2)
        d = date_from_filename(path)
        if d is not None:
            w["date"].setDate(QDate(d.year, d.month, d.day))
        self._loading_ui = False
        if d is not None and self.project.image1 is not None and self.project.image2 is not None:
            if date_from_filename(self.project.settings.image1) and date_from_filename(
                    self.project.settings.image2):
                self.chk_dates.setChecked(True)
        w["info"].setText(img.describe())
        self.log(f"Image {k}: {path} ({img.describe()})")
        if d is not None:
            self.log(f"Image {k} date from file name: {d.isoformat()}")
        for msg in notes:
            self.log("Note: " + msg)
        self.lbl_pair.setText("\n".join(notes))
        self._load_overview(k)
        self.lbl_summary.setText("No results yet.")
        self.btn_export.setEnabled(False)
        self.settings_from_ui()
        self.update_info()
        self.redraw(keep_view=False)

    def _load_overview(self, k: int):
        img = self.project.image1 if k == 1 else self.project.image2
        if img is None:
            self._overviews[k] = None
            return
        band = self.w1["band"].value() if k == 1 else self.w2["band"].value()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            arr, extent = img.overview(band)
        finally:
            QApplication.restoreOverrideCursor()
        self._overviews[k] = (arr, extent, stretch_limits(arr))

    def on_band_changed(self, k: int):
        if self._loading_ui:
            return
        self.settings_from_ui()
        self._load_overview(k)
        self.redraw()

    def on_dates_changed(self):
        if self._loading_ui:
            return
        for w in (self.w1, self.w2):
            w["date"].setEnabled(self.chk_dates.isChecked())
        self.settings_from_ui()
        dt = self.project.settings.dt_years()
        if self.chk_dates.isChecked() and dt is not None and dt < 0:
            self.log("Note: image 2 is older than image 1; velocities will point backwards in time.")
        self.update_info()
        if self.project.results is not None:
            self.project.refilter()
            self._after_results_changed()

    # ------------------------------------------------------------ matching
    def on_method_changed(self):
        if self._loading_ui:
            return
        method = self.cmb_method.currentData()
        self.sp_block.setEnabled(method != "PC")
        self._loading_ui = True
        self.sp_minpeak.setValue(DEFAULT_MIN_PEAK[method])
        self._loading_ui = False
        self.log(f"Method {method}: min. peak set to {DEFAULT_MIN_PEAK[method]} "
                 "(correlation values differ between methods).")
        self.update_info()

    def update_info(self):
        if self._loading_ui:
            return
        s = self.settings_from_ui()
        img = self.project.image1
        res_m = img.transform.res[0] if img is not None else None
        dt = s.dt_years()
        if s.method == "PC":
            maxd = s.search_size // 4
            txt = f"Window {s.search_size} px. Reliable up to about +/-{maxd} px"
        else:
            maxd = (s.search_size - s.block_size) // 2
            txt = f"Largest detectable displacement: +/-{maxd} px"
        if res_m:
            txt += f" = {maxd * res_m:g} m"
            if dt:
                txt += f" ({maxd * res_m / abs(dt):.3g} m/yr)"
            txt += f".\nGrid spacing {s.grid_spacing * res_m:g} m."
        else:
            txt += "."
        try:
            M.validate_sizes(s.method, s.block_size, s.search_size)
        except ValueError as exc:
            txt += f"\n⚠ {exc}"
        if img is not None:
            approx = math.ceil(img.height / s.grid_spacing) * math.ceil(img.width / s.grid_spacing)
            try:
                if approx > 3_000_000:
                    txt += f"\nUp to {approx:,} grid points: consider a larger spacing."
                else:
                    _, _, inside = self.project.grid_points()
                    txt += f"\n{int(inside.sum()):,} grid points in the area."
            except ValueError as exc:
                txt += f"\n⚠ {exc}"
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

    def run_matching(self):
        if self._thread is not None:
            return
        if not self.project.ready():
            QMessageBox.information(self, APP_NAME, "Load image 1 and image 2 first.")
            return
        s = self.settings_from_ui()
        try:
            M.validate_sizes(s.method, s.block_size, s.search_size)
            _, _, inside = self.project.grid_points()
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        if self.act_blink.isChecked():
            self.act_blink.setChecked(False)
        self.log(f"Run: {s.method}, block {s.block_size}, search {s.search_size}, grid "
                 f"{s.grid_spacing} px, sub-pixel {s.subpixel}, pre-filter {s.prefilter}; "
                 f"{int(inside.sum())} points.")
        self._set_running(True)
        self._thread = RunThread(self.project, self)
        self._thread.progressed.connect(self._on_progress)
        self._thread.succeeded.connect(self._on_run_ok)
        self._thread.failed.connect(self._on_run_failed)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.start()

    def cancel_run(self):
        if self._thread is not None:
            self._thread.cancel_event.set()
            self.btn_cancel.setEnabled(False)
            self.log("Cancelling...")

    def _set_running(self, running: bool):
        self.btn_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.tabs.widget(0).setEnabled(not running)
        self.tabs.widget(1).setEnabled(not running)
        self.act_poly.setEnabled(not running)
        self.act_rect.setEnabled(not running)
        self.act_clear.setEnabled(not running)
        if running:
            self.progress.setRange(0, 0)  # busy until the first progress report

    def _on_progress(self, done: int, total: int):
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)

    def _on_run_ok(self, res):
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.log(res.summary().replace("\n", " | "))
        self._after_results_changed()
        self.btn_export.setEnabled(True)

    def _on_run_failed(self, msg: str):
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        if msg.startswith("Run cancelled"):
            self.log(msg)
        else:
            self.error("Matching failed", msg)

    def _on_thread_finished(self):
        if self._thread is not None:
            self._thread.deleteLater()
        self._thread = None
        self._set_running(False)

    # ------------------------------------------------------------- filters
    def _azimuth_enabled(self, on):
        self.sp_azmin.setEnabled(bool(on))
        self.sp_azmax.setEnabled(bool(on))

    def on_filter_changed(self):
        if self._loading_ui:
            return
        self.update_info()
        if self.project.results is not None:
            self._filter_timer.start()

    def apply_filters_now(self):
        if self.project.results is None:
            return
        self.settings_from_ui()
        self.project.refilter()
        self._after_results_changed()

    def _after_results_changed(self):
        res = self.project.results
        if res is not None:
            self.lbl_summary.setText(res.summary())
        self.redraw()

    # ------------------------------------------------------------- drawing
    def _show_background(self, k):
        if k not in (1, 2):
            return
        self._shown = k
        ov = self._overviews.get(k)
        if self._bg is not None and ov is not None:
            arr, extent, lim = ov
            self._bg.set_data(arr)
            self._bg.set_extent(extent)
            self._bg.set_clim(*lim)
            self._set_title()
            self.canvas.draw_idle()
        else:
            self.redraw()

    def _set_title(self):
        s = self.project.settings
        k = self._shown
        name = os.path.basename(s.image1 if k == 1 else s.image2)
        date = s.date1 if k == 1 else s.date2
        self.ax.set_title(f"Image {k}: {name}" + (f"  ({date})" if date else ""), fontsize=9)

    def redraw(self, keep_view: bool = True):
        self._cancel_selector()
        ax = self.ax
        view = (ax.get_xlim(), ax.get_ylim()) if keep_view and ax.has_data() else None
        ax.clear()
        self._bg = None
        k = self._shown if self._overviews.get(self._shown) else (1 if self._overviews.get(1) else 2)
        ov = self._overviews.get(k)
        if ov is None:
            ax.text(0.5, 0.5, "Open two GeoTIFFs\n(File > Open image 1 / Open image 2)",
                    ha="center", va="center", transform=ax.transAxes, color="0.4")
            ax.set_xticks([])
            ax.set_yticks([])
            self.cax.set_visible(False)
            self.canvas.draw_idle()
            return
        self._shown = k
        arr, extent, lim = ov
        self._bg = draw_background(ax, arr, extent, lim)
        draw_aoi(ax, self.project.settings.aoi)
        res = self.project.results
        mode = self.cmb_mode.currentData()
        self.lbl_display.setText("")
        if res is not None and mode != "none":
            scale, label = draw_results(ax, self.cax, res, mode=mode,
                                        arrow_scale=self.sp_arrow.value(),
                                        show_rejected=self.chk_rejected.isChecked(),
                                        cmap=self.cmb_cmap.currentData(),
                                        vmax=self.sp_vmax.value())
            if mode in ("vectors", "both"):
                self.lbl_display.setText(f"Arrows exaggerated {scale:.3g} x")
        else:
            self.cax.clear()
            self.cax.set_visible(False)
        ax.set_aspect("equal", adjustable="datalim")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=7)
        self._set_title()
        if view is not None:
            ax.set_xlim(view[0])
            ax.set_ylim(view[1])
        else:
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            self.navbar.update()  # new home view for the toolbar
        self.canvas.draw_idle()

    # ----------------------------------------------------------------- AOI
    def _nav_mode(self) -> str:
        mode = getattr(self.navbar, "mode", "")
        return str(getattr(mode, "value", mode) or "")

    def _nav_off(self):
        mode = self._nav_mode()
        if "pan" in mode:
            self.navbar.pan()
        elif "zoom" in mode:
            self.navbar.zoom()

    def _cancel_selector(self):
        if self._selector is not None:
            with contextlib.suppress(Exception):
                self._selector.set_active(False)
                self._selector.disconnect_events()
            self._selector = None

    def _need_images(self) -> bool:
        if self._overviews.get(1) is None:
            QMessageBox.information(self, APP_NAME, "Load image 1 first.")
            return False
        return True

    def start_draw_polygon(self):
        if not self._need_images():
            return
        self._nav_off()
        self.act_inspect.setChecked(False)
        self._cancel_selector()
        self._selector = PolygonSelector(self.ax, self._on_polygon, useblit=True,
                                         props=dict(color=AOI_COLOR, lw=1.5))
        self.statusBar().showMessage("Click the polygon vertices; click the first vertex to close it.")

    def start_draw_rect(self):
        if not self._need_images():
            return
        self._nav_off()
        self.act_inspect.setChecked(False)
        self._cancel_selector()
        self._selector = RectangleSelector(self.ax, self._on_rect, useblit=True, button=[1],
                                           props=dict(facecolor="none", edgecolor=AOI_COLOR, lw=1.5))
        self.statusBar().showMessage("Drag a rectangle.")

    def _set_aoi(self, pts):
        self.project.settings.aoi = [[float(x), float(y)] for x, y in pts]
        self.log(f"Area of interest set ({len(pts)} vertices).")
        self.statusBar().clearMessage()
        QTimer.singleShot(0, self._aoi_changed)

    def _aoi_changed(self):
        self._cancel_selector()
        self.update_info()
        self.redraw()

    def _on_polygon(self, verts):
        if len(verts) >= 3:
            self._set_aoi(verts)

    def _on_rect(self, eclick, erelease):
        x0, x1 = sorted((eclick.xdata, erelease.xdata))
        y0, y1 = sorted((eclick.ydata, erelease.ydata))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            return
        self._set_aoi([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    def clear_aoi(self):
        self._cancel_selector()
        self.project.settings.aoi = []
        self.log("Area of interest cleared: the whole image will be processed.")
        self.update_info()
        self.redraw()

    # ------------------------------------------------------------- inspect
    def set_inspect_mode(self, on: bool):
        if on:
            self._nav_off()
            self._cancel_selector()
            self.dock_insp.show()
            self.statusBar().showMessage("Inspect: click a point on the map.")
        else:
            self.statusBar().clearMessage()

    def _on_canvas_click(self, event):
        if (not self.act_inspect.isChecked() or event.inaxes is not self.ax or event.button != 1
                or self._nav_mode()):
            return
        if not self.project.ready():
            QMessageBox.information(self, APP_NAME, "Load both images first.")
            return
        self.inspect_point(event.xdata, event.ydata)

    def inspect_point(self, x: float, y: float):
        s = self.settings_from_ui()
        try:
            info = self.project.test_point(x, y)
        except Exception as exc:
            self.error("Inspect failed", str(exc))
            return
        draw_inspector(self.insp_fig, info, s.method)
        self.insp_canvas.draw_idle()
        m = info["result"]
        lines = [f"x {info['x']:.1f}   y {info['y']:.1f}   (row {info['row']}, col {info['col']})"]
        if math.isfinite(m.dx):
            lines.append(f"East {info['east']:+.2f} m   North {info['north']:+.2f} m   "
                         f"|d| {info['displacement']:.2f} m   azimuth {info['azimuth']:.0f}°")
            if math.isfinite(info["velocity"]):
                lines.append(f"Velocity {info['velocity']:.2f} m/yr")
            verdict = []
            if m.flag != M.OK:
                verdict.append(M.FLAG_NAMES[m.flag])
            if m.peak < s.min_peak:
                verdict.append("below min. peak")
            if s.min_peak_ratio > 1 and m.peak_ratio < s.min_peak_ratio:
                verdict.append("below min. peak ratio")
            d_px = math.hypot(info["dx"], info["dy"])
            if 0 < s.max_displacement_px < d_px:
                verdict.append("above max. displacement")
            if d_px < s.min_displacement_px:
                verdict.append("below min. displacement")
            elif s.azimuth_filter and not azimuth_in_range(info["azimuth"], s.azimuth_min, s.azimuth_max):
                verdict.append("outside azimuth range")
            lines.append("Would be rejected: " + ", ".join(verdict) if verdict
                         else "Passes the point filters.")
        self.insp_text.setText("\n".join(lines))
        for line in self._marks:
            with contextlib.suppress(Exception):
                line.remove()
        self._marks = self.ax.plot([info["x"]], [info["y"]], "+", color=AOI_COLOR, ms=14, mew=2,
                                   zorder=6)
        self.canvas.draw_idle()

    # --------------------------------------------------------------- blink
    def toggle_blink(self, on: bool):
        if on:
            if self._overviews.get(1) is None or self._overviews.get(2) is None:
                QMessageBox.information(self, APP_NAME, "Blinking needs both images.")
                self.act_blink.setChecked(False)
                return
            self._blink_timer.start()
        else:
            self._blink_timer.stop()
            self._show_background(self.cmb_bg.currentData())

    def _blink_step(self):
        self._show_background(2 if self._shown == 1 else 1)

    # --------------------------------------------------------------- mouse
    def _on_mouse_move(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        txt = f"x {event.xdata:.1f}   y {event.ydata:.1f}"
        img = self.project.image1
        if img is not None:
            col, row = img.transform.to_pixel(event.xdata, event.ydata)
            txt += f"   |   image 1 row {int(math.floor(row))}, col {int(math.floor(col))}"
        self.statusBar().showMessage(txt)

    # ------------------------------------------------------- files / export
    def export_results(self):
        res = self.project.results
        if res is None:
            QMessageBox.information(self, APP_NAME, "Run the matching first.")
            return
        self.settings_from_ui()
        base = os.path.splitext(os.path.basename(self.project.settings.image1))[0]
        default = os.path.join(self._last_dir, f"{base}_{res.settings.method.lower()}")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export results (file name prefix)", default, "All files (*)")
        if not path:
            return
        prefix = os.path.splitext(path)[0]
        self._last_dir = os.path.dirname(prefix)
        try:
            files = export_all(res, prefix, self.project.image1)
        except Exception as exc:
            self.error("Export failed", f"{exc}\n\n{traceback.format_exc()}")
            return
        for f in files:
            self.log(f"Wrote {f}")
        QMessageBox.information(self, APP_NAME, "Wrote:\n" + "\n".join(os.path.basename(f) for f in files))

    def save_settings_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save settings", os.path.join(
            self._last_dir, "corrsurf_settings.json"), "JSON (*.json)")
        if not path:
            return
        self.settings_from_ui().save(path)
        self.log(f"Settings saved to {path}")

    def load_settings_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", self._last_dir, "JSON (*.json)")
        if path:
            self.load_settings(path)

    def load_settings(self, path: str):
        try:
            s = Settings.load(path)
        except Exception as exc:
            self.error("Could not read settings", str(exc))
            return
        self.project.close()
        self.project = Project(s)
        msgs = []
        try:
            msgs = self.project.open_from_settings()
        except Exception as exc:
            self.error("Could not open the images in the settings file", str(exc))
        self.ui_from_settings(s)
        for k, w in ((1, self.w1), (2, self.w2)):
            img = self.project.image1 if k == 1 else self.project.image2
            w["info"].setText(img.describe() if img is not None else "")
            self._load_overview(k)
        self.lbl_pair.setText("\n".join(msgs))
        self.lbl_summary.setText("No results yet.")
        self.btn_export.setEnabled(False)
        self.log(f"Settings loaded from {path}")
        self.redraw(keep_view=False)

    def show_guide(self):
        QMessageBox.information(self, f"{APP_NAME} quick guide", GUIDE)

    def show_about(self):
        QMessageBox.about(self, f"About {APP_NAME}", (
            f"<b>{APP_NAME} {__version__}</b><br>by Sebasti&aacute;n Vivero<br>License: GPL-3.0-or-later<br><br>"
            "Area-based image matching (feature tracking) "
            "for surface displacements of glaciers, rock glaciers and landslides.<br><br>"
            "Methods: normalized cross-correlation (Kaab &amp; Vollmer 2000), orientation "
            "correlation (Fitch et al. 2002; Heid &amp; Kaab 2012) and phase correlation "
            "(Kuglin &amp; Hines 1975). Independent implementation; not affiliated with CIAS."))

    def closeEvent(self, event):
        if self._thread is not None:
            self._thread.cancel_event.set()
            self._thread.wait(5000)
        self._blink_timer.stop()
        self.project.close()
        parallel.shutdown()
        super().closeEvent(event)


def main(argv=None):
    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(APP_NAME)
    win = MainWindow()
    win.show()
    args = sys.argv[1:] if argv is None else argv[1:]
    if args and args[0].lower().endswith(".json"):
        win.load_settings(args[0])
    elif len(args) >= 2:
        win.open_image(1, args[0])
        win.open_image(2, args[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
