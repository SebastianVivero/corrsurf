"""Result layers in the QGIS project: velocity vectors, rejected points, magnitude raster."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np
from qgis.core import (
    QgsArrowSymbolLayer, QgsCategorizedSymbolRenderer, QgsColorRampShader, QgsFeature,
    QgsFillSymbol, QgsGeometry, QgsGraduatedSymbolRenderer, QgsLineSymbol, QgsMarkerSymbol,
    QgsPointXY, QgsProject, QgsRasterLayer, QgsRasterShader, QgsRendererCategory,
    QgsRendererRange, QgsSingleBandPseudoColorRenderer, QgsSingleSymbolRenderer,
    QgsVectorLayer,
)
from qgis.PyQt.QtGui import QColor

from . import colors
from .engine import matching as M
from .engine.raster import write_geotiff

VEC_FIELDS = [("east", "double"), ("north", "double"), ("displacement", "double"),
              ("velocity", "double"), ("azimuth", "double"), ("peak", "double"),
              ("peak_ratio", "double"), ("dx_px", "double"), ("dy_px", "double"),
              ("back_err", "double"), ("row", "integer"), ("col", "integer")]
REJ_FIELDS = [("flag", "integer"), ("flag_name", "string"), ("peak", "double"),
              ("peak_ratio", "double"), ("dx_px", "double"), ("dy_px", "double"),
              ("row", "integer"), ("col", "integer")]


@dataclass
class LayerOptions:
    arrow_scale: float = 0.0  # 0 = automatic
    vmax: float = 0.0  # 0 = automatic (99th percentile)
    cmap: str = "Plasma"
    classes: int = 8
    show_rejected: bool = False
    raster: bool = True


def _num(v, nd: int = 4):
    v = float(v)
    return None if not np.isfinite(v) else round(v, nd)


def _memory_layer(geom: str, crs, fields, name: str) -> QgsVectorLayer:
    query = [f"crs={crs.authid()}"] if crs.authid() else []
    query += [f"field={n}:{t}" for n, t in fields]
    lyr = QgsVectorLayer(f"{geom}?{'&'.join(query)}", name, "memory")
    lyr.setCrs(crs)
    return lyr


def _replace_features(lyr: QgsVectorLayer, feats) -> None:
    pr = lyr.dataProvider()
    if not pr.truncate():
        pr.deleteFeatures(lyr.allFeatureIds())
    pr.addFeatures(feats)
    lyr.updateExtents()


def _colorize(sym, color: QColor):
    sym.setColor(color)
    for i in range(sym.symbolLayerCount()):
        sub = sym.symbolLayer(i).subSymbol()
        if sub is not None:
            sub.setColor(color)
    return sym


def arrow_symbol(color: str = "255,0,0") -> QgsLineSymbol:
    arrow = QgsArrowSymbolLayer()
    arrow.setIsCurved(False)
    arrow.setIsRepeated(False)
    arrow.setArrowWidth(0.3)
    arrow.setArrowStartWidth(0.3)
    arrow.setHeadLength(1.6)
    arrow.setHeadThickness(1.0)
    arrow.setSubSymbol(QgsFillSymbol.createSimple({"color": color, "outline_style": "no"}))
    return QgsLineSymbol([arrow])


def class_breaks(vmax: float, n: int):
    edges = np.linspace(0.0, vmax, n + 1)
    out = []
    for i in range(n):
        lo, hi = float(edges[i]), float(edges[i + 1])
        last = i == n - 1
        label = f"≥ {lo:.3g}" if last else f"{lo:.3g} – {hi:.3g}"
        out.append((lo, 1e12 if last else hi, label, (i + 0.5) / n))
    return out


def graduated_renderer(field: str, vmax: float, cmap: str, n: int) -> QgsGraduatedSymbolRenderer:
    base = arrow_symbol()
    ranges = []
    for lo, hi, label, t in class_breaks(vmax, n):
        sym = _colorize(base.clone(), QColor(*colors.rgb(cmap, t)))
        ranges.append(QgsRendererRange(lo, hi, sym, label))
    return QgsGraduatedSymbolRenderer(field, ranges)


class ResultLayers:
    """Creates, restyles and refreshes the layers of one run in a layer-tree group."""

    def __init__(self, group_name: str, crs, like_image):
        self.group_name = group_name
        self.crs = crs
        self.like = like_image  # engine RasterImage used as template for GeoTIFFs
        self.ids: dict = {}
        self.tmpdir = tempfile.mkdtemp(prefix="corrsurf_")
        self._nraster = 0

    # --------------------------------------------------------- helpers
    def layer(self, role: str):
        lid = self.ids.get(role)
        return QgsProject.instance().mapLayer(lid) if lid else None

    def group(self):
        root = QgsProject.instance().layerTreeRoot()
        g = root.findGroup(self.group_name)
        if g is None:
            g = root.insertGroup(0, self.group_name)
        return g

    def _add(self, role: str, lyr, visible: bool = True, top: bool = True):
        QgsProject.instance().addMapLayer(lyr, False)
        g = self.group()
        node = g.insertLayer(0, lyr) if top else g.addLayer(lyr)
        node.setItemVisibilityChecked(visible)
        self.ids[role] = lyr.id()

    def set_visible(self, role: str, visible: bool):
        lyr = self.layer(role)
        if lyr is not None:
            node = QgsProject.instance().layerTreeRoot().findLayer(lyr.id())
            if node is not None:
                node.setItemVisibilityChecked(visible)

    # ----------------------------------------------------------- update
    def update(self, res, opts: LayerOptions) -> dict:
        """(Re)build all layers from ``res``; returns what was used for display."""
        scale = opts.arrow_scale if opts.arrow_scale > 0 else res.auto_arrow_scale()
        mag, label = res.magnitude()
        field = "velocity" if res.dt_years else "displacement"
        valid = res.valid
        if opts.vmax > 0:
            vmax = opts.vmax
        elif valid.any():
            vmax = float(np.percentile(mag[valid], 99)) or 1.0
        else:
            vmax = 1.0
        self._update_vectors(res, scale, field, vmax, opts, label)
        self._update_rejected(res, opts)
        self._update_raster(res, field, vmax, opts, label)
        return {"scale": scale, "vmax": vmax, "label": label}

    def _update_vectors(self, res, scale, field, vmax, opts, label):
        lyr = self.layer("vectors")
        if lyr is None:
            lyr = _memory_layer("LineString", self.crs, VEC_FIELDS, "vectors")
            self._add("vectors", lyr)
        fields = lyr.fields()
        idx = np.flatnonzero(res.valid.ravel())
        back = res.back_error if res.back_error is not None else np.full(res.shape, np.nan)
        cols = [res.east, res.north, res.displacement, res.velocity, res.azimuth, res.peak,
                res.peak_ratio, res.dx, res.dy, back]
        flat = [np.asarray(c).ravel()[idx] for c in cols]
        rr, cc = np.meshgrid(res.rows, res.cols, indexing="ij")
        rows, colsi = rr.ravel()[idx], cc.ravel()[idx]
        x, y = res.x.ravel()[idx], res.y.ravel()[idx]
        feats = []
        for k in range(idx.size):
            f = QgsFeature(fields)
            x0, y0 = float(x[k]), float(y[k])
            x1, y1 = x0 + float(flat[0][k]) * scale, y0 + float(flat[1][k]) * scale
            f.setGeometry(QgsGeometry.fromPolylineXY([QgsPointXY(x0, y0), QgsPointXY(x1, y1)]))
            f.setAttributes([_num(a[k]) for a in flat] + [int(rows[k]), int(colsi[k])])
            feats.append(f)
        _replace_features(lyr, feats)
        lyr.setName(f"vectors - {label} (arrows x{scale:.3g})")
        lyr.setRenderer(graduated_renderer(field, vmax, opts.cmap, opts.classes))
        lyr.triggerRepaint()

    def _update_rejected(self, res, opts):
        lyr = self.layer("rejected")
        if lyr is None:
            lyr = _memory_layer("Point", self.crs, REJ_FIELDS, "rejected points")
            sym = QgsMarkerSymbol.createSimple({"name": "cross2", "color": "255,82,82",
                                                "outline_color": "255,82,82", "size": "1.8"})
            lyr.setRenderer(QgsSingleSymbolRenderer(sym))
            self._add("rejected", lyr, visible=opts.show_rejected)
        fields = lyr.fields()
        flag = res.flag.ravel()
        idx = np.flatnonzero(flag > M.OK)
        rr, cc = np.meshgrid(res.rows, res.cols, indexing="ij")
        x, y = res.x.ravel()[idx], res.y.ravel()[idx]
        pk, pr, dx, dy = (np.asarray(a).ravel()[idx] for a in (res.peak, res.peak_ratio, res.dx, res.dy))
        rows, cols = rr.ravel()[idx], cc.ravel()[idx]
        feats = []
        for k in range(idx.size):
            f = QgsFeature(fields)
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(float(x[k]), float(y[k]))))
            fl = int(flag[idx[k]])
            f.setAttributes([fl, M.FLAG_NAMES[fl], _num(pk[k]), _num(pr[k]), _num(dx[k]),
                             _num(dy[k]), int(rows[k]), int(cols[k])])
            feats.append(f)
        _replace_features(lyr, feats)
        lyr.setName(f"rejected points ({idx.size})")
        self.set_visible("rejected", opts.show_rejected)
        lyr.triggerRepaint()

    def _update_raster(self, res, field, vmax, opts, label):
        old = self.layer("raster")
        if old is not None:
            QgsProject.instance().removeMapLayer(old.id())
        self.ids.pop("raster", None)
        if not opts.raster:
            return
        self._nraster += 1
        path = os.path.join(self.tmpdir, f"{field}_{self._nraster}.tif")
        mag, _ = res.magnitude()
        write_geotiff(path, [np.where(res.valid, mag, np.nan)], [field], res.grid_transform, self.like)
        lyr = QgsRasterLayer(path, f"{label} raster")
        if not lyr.isValid():
            raise RuntimeError(f"Could not load {path}")
        lyr.setCrs(self.crs)
        fcn = QgsColorRampShader(0.0, float(vmax))
        items = []
        for t in np.linspace(0.0, 1.0, 11):
            items.append(QgsColorRampShader.ColorRampItem(float(t * vmax), QColor(*colors.rgb(opts.cmap, t)),
                                                          f"{t * vmax:.3g}"))
        fcn.setColorRampItemList(items)
        shader = QgsRasterShader(0.0, float(vmax))
        shader.setRasterShaderFunction(fcn)
        renderer = QgsSingleBandPseudoColorRenderer(lyr.dataProvider(), 1, shader)
        renderer.setOpacity(0.75)
        lyr.setRenderer(renderer)
        self._add("raster", lyr, visible=True, top=False)
        lyr.triggerRepaint()


COREG_FIELDS = [("point", "integer"), ("residual_x", "double"), ("residual_y", "double"),
                ("residual", "double"), ("peak", "double"), ("used", "integer"), ("status", "string")]


class CoregLayers(ResultLayers):
    """Stable points of the co-registration and their residual vectors."""

    def __init__(self, crs, group_name: str = "CorrSurf co-registration"):
        super().__init__(group_name, crs, None)

    def update(self, cr) -> float:
        """Show a CoregResult; returns the exaggeration of the residual arrows."""
        used = cr.used
        r = np.hypot(cr.vx, cr.vy)
        rf = r[used & np.isfinite(r)]
        x, y = np.asarray(cr.x1, float), np.asarray(cr.y1, float)
        diag = float(np.hypot(np.ptp(x), np.ptp(y))) if x.size > 1 else 1.0
        p95 = float(np.percentile(rf, 95)) if rf.size else 0.0
        scale = 0.03 * diag / p95 if p95 > 0 else 1.0

        pts = self.layer("points")
        if pts is None:
            pts = _memory_layer("Point", self.crs, COREG_FIELDS, "stable points")
            cats = [QgsRendererCategory(1, QgsMarkerSymbol.createSimple(
                        {"name": "circle", "color": "40,180,80", "outline_color": "255,255,255",
                         "size": "2.2"}), "used"),
                    QgsRendererCategory(0, QgsMarkerSymbol.createSimple(
                        {"name": "cross2", "color": "230,40,40", "outline_color": "230,40,40",
                         "size": "2.4"}), "not used")]
            pts.setRenderer(QgsCategorizedSymbolRenderer("used", cats))
            self._add("points", pts)
        vec = self.layer("residuals")
        if vec is None:
            vec = _memory_layer("LineString", self.crs, COREG_FIELDS, "residuals")
            vec.setRenderer(QgsSingleSymbolRenderer(arrow_symbol("20,90,200")))
            self._add("residuals", vec, top=False)
        fp, fv = pts.fields(), vec.fields()
        pfeats, vfeats = [], []
        for i in range(len(cr.status)):
            attrs = [i + 1, _num(cr.vx[i]), _num(cr.vy[i]), _num(r[i]), _num(cr.peak[i]),
                     int(used[i]), str(cr.status[i])]
            p0 = QgsPointXY(float(x[i]), float(y[i]))
            f = QgsFeature(fp)
            f.setGeometry(QgsGeometry.fromPointXY(p0))
            f.setAttributes(attrs)
            pfeats.append(f)
            if np.isfinite(r[i]):
                g = QgsFeature(fv)
                p1 = QgsPointXY(float(x[i] + cr.vx[i] * scale), float(y[i] + cr.vy[i] * scale))
                g.setGeometry(QgsGeometry.fromPolylineXY([p0, p1]))
                g.setAttributes(attrs)
                vfeats.append(g)
        _replace_features(pts, pfeats)
        _replace_features(vec, vfeats)
        pts.setName(f"stable points ({int(used.sum())} of {len(cr.status)} used)")
        vec.setName(f"residuals (arrows x{scale:.3g})")
        pts.triggerRepaint()
        vec.triggerRepaint()
        return scale
