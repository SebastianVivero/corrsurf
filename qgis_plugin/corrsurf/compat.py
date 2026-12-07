"""Small helpers so the plugin runs on QGIS 3.28+ (Qt5) and QGIS 4 (Qt6)."""
from __future__ import annotations

from qgis.core import Qgis, QgsMapLayerProxyModel, QgsWkbTypes
from qgis.gui import QgsFileWidget, QgsVertexMarker

try:  # Qt6 moved QAction to QtGui
    from qgis.PyQt.QtGui import QAction  # noqa: F401
except ImportError:  # pragma: no cover - Qt5
    from qgis.PyQt.QtWidgets import QAction  # noqa: F401


def pick(*candidates):
    """Return the first attribute path that exists, e.g. pick((Qgis, "MessageLevel.Info"))."""
    for base, dotted in candidates:
        obj = base
        try:
            for part in dotted.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("none of " + ", ".join(d for _, d in candidates))


RASTER_FILTER = pick((Qgis, "LayerFilter.RasterLayer"),
                     (QgsMapLayerProxyModel, "Filter.RasterLayer"),
                     (QgsMapLayerProxyModel, "RasterLayer"))
POLYGON_FILTER = pick((Qgis, "LayerFilter.PolygonLayer"),
                      (QgsMapLayerProxyModel, "Filter.PolygonLayer"),
                      (QgsMapLayerProxyModel, "PolygonLayer"))
GEOM_POLYGON = pick((Qgis, "GeometryType.Polygon"),
                    (QgsWkbTypes, "GeometryType.PolygonGeometry"),
                    (QgsWkbTypes, "PolygonGeometry"))
MSG_INFO = pick((Qgis, "MessageLevel.Info"), (Qgis, "Info"))
MSG_WARNING = pick((Qgis, "MessageLevel.Warning"), (Qgis, "Warning"))
MSG_CRITICAL = pick((Qgis, "MessageLevel.Critical"), (Qgis, "Critical"))
MSG_SUCCESS = pick((Qgis, "MessageLevel.Success"), (Qgis, "Success"))
DIRECTORY_MODE = pick((QgsFileWidget, "StorageMode.GetDirectory"), (QgsFileWidget, "GetDirectory"))
ICON_CROSS = pick((QgsVertexMarker, "IconType.ICON_CROSS"), (QgsVertexMarker, "ICON_CROSS"))
POINT_FILTER = pick((Qgis, "LayerFilter.PointLayer"),
                    (QgsMapLayerProxyModel, "Filter.PointLayer"),
                    (QgsMapLayerProxyModel, "PointLayer"))
FILE_MODE = pick((QgsFileWidget, "StorageMode.GetFile"), (QgsFileWidget, "GetFile"))
