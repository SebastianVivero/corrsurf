"""Plugin entry point: toolbar button, Raster menu entry and the dock widget."""
from __future__ import annotations

import os

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon

from .compat import QAction

MENU = "&CorrSurf"


class CorrSurfPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.dock = None

    def initGui(self):  # noqa: N802 - QGIS API name
        icon = QIcon(os.path.join(os.path.dirname(__file__), "icon.png"))
        self.action = QAction(icon, "CorrSurf (feature tracking)", self.iface.mainWindow())
        self.action.setCheckable(True)
        self.action.setToolTip("CorrSurf: displacement and velocity by image correlation")
        self.action.toggled.connect(self.toggle_dock)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToRasterMenu(MENU, self.action)

    def toggle_dock(self, show: bool):
        if show:
            if self.dock is None:
                from .dock import CorrSurfDock

                self.dock = CorrSurfDock(self.iface, self.iface.mainWindow())
                self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
                self.dock.visibilityChanged.connect(self._on_visibility)
            self.dock.show()
            self.dock.raise_()
        elif self.dock is not None:
            self.dock.hide()

    def _on_visibility(self, visible: bool):
        if self.action is not None and self.action.isChecked() != visible:
            self.action.blockSignals(True)
            self.action.setChecked(visible)
            self.action.blockSignals(False)

    def unload(self):
        if self.dock is not None:
            self.dock.cleanup()
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = None
        if self.action is not None:
            self.iface.removePluginRasterMenu(MENU, self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action.deleteLater()
            self.action = None
