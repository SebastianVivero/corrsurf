"""
GeoTIFF access with interchangeable backends.

* ``gdal``     - GDAL Python bindings (always present inside QGIS).
* ``rasterio`` - convenient for the standalone application.
* ``tifffile`` - minimal fallback for north-up GeoTIFFs whose pixel grids
  already line up (no resampling).

Backends are imported lazily, in the order given by ``BACKENDS`` (the QGIS
plugin sets it to ``["gdal"]`` so that no second copy of GDAL is loaded).
GDAL and rasterio resample image 2 onto the pixel grid of image 1 when the
two grids differ.
"""
from __future__ import annotations

import datetime as _dt
import importlib
import math
import re
import warnings
from dataclasses import dataclass

import numpy as np

BACKENDS = ["rasterio", "gdal", "tifffile"]
_MODULES: dict = {}


def _module(name: str):
    """Import a backend on first use; returns None if it is not installed."""
    if name not in _MODULES:
        try:
            if name == "gdal":
                gdal = importlib.import_module("osgeo.gdal")
                osr = importlib.import_module("osgeo.osr")
                _MODULES[name] = (gdal, osr)
            elif name == "rasterio":
                rio = importlib.import_module("rasterio")
                importlib.import_module("rasterio.warp")
                importlib.import_module("rasterio.windows")
                _MODULES[name] = rio
            elif name == "tifffile":
                _MODULES[name] = importlib.import_module("tifffile")
            else:
                raise ValueError(name)
        except ImportError:
            _MODULES[name] = None
    return _MODULES[name]


def backend_available(name: str) -> bool:
    return _module(name) is not None


# ----------------------------------------------------------- transform
@dataclass(frozen=True)
class GeoTransform:
    """Affine pixel -> map transform (rasterio ``a b c d e f`` order).

    ``x = a*col + b*row + c`` and ``y = d*col + e*row + f`` where ``col`` and
    ``row`` are pixel-edge coordinates (use ``+0.5`` for pixel centres).
    """

    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    @classmethod
    def from_gdal(cls, gt) -> "GeoTransform":
        return cls(gt[1], gt[2], gt[0], gt[4], gt[5], gt[3])

    def to_gdal(self):
        return (self.c, self.a, self.b, self.f, self.d, self.e)

    def as_tuple(self):
        return (self.a, self.b, self.c, self.d, self.e, self.f)

    def to_map(self, col, row):
        return (self.a * col + self.b * row + self.c,
                self.d * col + self.e * row + self.f)

    def to_pixel(self, x, y):
        det = self.a * self.e - self.b * self.d
        x0, y0 = np.asarray(x) - self.c, np.asarray(y) - self.f
        col = (self.e * x0 - self.b * y0) / det
        row = (-self.d * x0 + self.a * y0) / det
        return col, row

    def vector_to_map(self, dcol, drow):
        """Convert a pixel displacement to a map displacement (east, north)."""
        return (self.a * dcol + self.b * drow, self.d * dcol + self.e * drow)

    @property
    def is_north_up(self) -> bool:
        return abs(self.b) < 1e-12 and abs(self.d) < 1e-12 and self.a > 0 and self.e < 0

    @property
    def res(self) -> tuple[float, float]:
        return (math.hypot(self.a, self.d), math.hypot(self.b, self.e))

    def shifted(self, row0: float, col0: float) -> "GeoTransform":
        """Transform of a window whose top-left pixel is (row0, col0)."""
        x, y = self.to_map(col0, row0)
        return GeoTransform(self.a, self.b, x, self.d, self.e, y)

    def grid(self, row0: int, col0: int, step: int) -> "GeoTransform":
        """Transform of a point grid: cell (0, 0) is centred on pixel (row0, col0)."""
        oc = col0 + 0.5 - step / 2.0
        orow = row0 + 0.5 - step / 2.0
        x, y = self.to_map(oc, orow)
        return GeoTransform(self.a * step, self.b * step, x, self.d * step, self.e * step, y)


# ------------------------------------------------------------ GeoTIFF keys
def _parse_geokeys(gkd, dbl, asc) -> dict:
    keys: dict = {}
    if gkd is None:
        return keys
    v = [int(x) for x in gkd]
    for k in range(v[3]):
        kid, loc, cnt, off = v[4 + 4 * k : 8 + 4 * k]
        if loc == 0:
            keys[kid] = off
        elif loc == 34736 and dbl is not None:
            keys[kid] = tuple(dbl[off : off + cnt])
        elif loc == 34737 and asc is not None:
            keys[kid] = asc[off : off + cnt].rstrip("|")
    return keys


def date_from_filename(path: str) -> _dt.date | None:
    """Find an acquisition date such as 20200815 or 2020-08-15 in a file name."""
    name = re.split(r"[\\/]", str(path))[-1]
    pats = [r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)",
            r"(?<!\d)((?:19|20)\d{2})[-_.](\d{2})[-_.](\d{2})(?!\d)"]
    for pat in pats:
        for m in re.finditer(pat, name):
            try:
                return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                continue
    return None


# --------------------------------------------------------------- raster
class RasterImage:
    """A single- or multi-band georeferenced raster."""

    def __init__(self, path: str, backends=None):
        self.path = str(path)
        self._rio = None  # rasterio dataset
        self._gds = None  # GDAL dataset
        self._srs = None  # osr.SpatialReference
        self._data = None  # tifffile array (bands, rows, cols)
        self._geotags = None
        self.crs_wkt = None
        order = list(backends or BACKENDS)
        for name in order:
            if _module(name) is None:
                continue
            getattr(self, f"_open_{name}")()
            return
        raise RuntimeError("No raster library found. Install GDAL or rasterio "
                           f"(tried: {', '.join(order)}).")

    # ---------------------------------------------------------- opening
    def _open_rasterio(self):
        rio = _module("rasterio")
        ds = rio.open(self.path)
        self._rio = ds
        self.backend = "rasterio"
        self.width, self.height, self.count = ds.width, ds.height, ds.count
        self.dtype = str(ds.dtypes[0])
        self.nodata = ds.nodata
        self.transform = GeoTransform(*tuple(ds.transform)[:6])
        crs = ds.crs
        self.crs_wkt = crs.to_wkt() if crs else None
        try:
            self.epsg = crs.to_epsg() if crs else None
        except Exception:
            self.epsg = None
        self.is_geographic = bool(crs and crs.is_geographic)
        if crs is None:
            self.crs_name = "no CRS"
        elif self.epsg:
            self.crs_name = f"EPSG:{self.epsg}"
        else:
            self.crs_name = (crs.to_string() or "custom CRS")[:60]
        self.band_names = [d or f"Band {i + 1}" for i, d in enumerate(ds.descriptions)]

    def _open_gdal(self):
        gdal, osr = _module("gdal")
        ds = gdal.Open(self.path)
        if ds is None:
            raise IOError(f"GDAL could not open {self.path}: {gdal.GetLastErrorMsg()}")
        self._gds = ds
        self.backend = "gdal"
        self.width, self.height, self.count = ds.RasterXSize, ds.RasterYSize, ds.RasterCount
        b1 = ds.GetRasterBand(1)
        self.dtype = gdal.GetDataTypeName(b1.DataType)
        self.nodata = b1.GetNoDataValue()
        self.transform = GeoTransform.from_gdal(ds.GetGeoTransform())
        wkt = ds.GetProjection() or ""
        self.epsg, self.is_geographic, self.crs_name = None, False, "no CRS"
        if wkt:
            srs = osr.SpatialReference()
            srs.ImportFromWkt(wkt)
            self._srs, self.crs_wkt = srs, wkt
            code, auth = srs.GetAuthorityCode(None), srs.GetAuthorityName(None)
            if code and (auth or "").upper() == "EPSG":
                self.epsg = int(code)
            self.is_geographic = bool(srs.IsGeographic())
            self.crs_name = f"EPSG:{self.epsg}" if self.epsg else (srs.GetName() or "custom CRS")
        self.band_names = [ds.GetRasterBand(i).GetDescription() or f"Band {i}"
                           for i in range(1, self.count + 1)]

    def _open_tifffile(self):
        tifffile = _module("tifffile")
        self.backend = "tifffile"
        with tifffile.TiffFile(self.path) as tf:
            tags = tf.pages[0].tags

            def tag(code):
                t = tags.get(code)
                return None if t is None else t.value

            series = tf.series[0]
            arr = series.asarray()
            axes = series.axes
            scale, tie, mtx = tag(33550), tag(33922), tag(34264)
            gkd, dbl, asc = tag(34735), tag(34736), tag(34737)
            nod = tag(42113)
        if arr.ndim == 2:
            arr = arr[None]
        elif axes.endswith("S"):
            arr = np.moveaxis(arr, -1, 0)
        else:
            arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
        self._data = arr
        self.count, self.height, self.width = arr.shape
        self.dtype = str(arr.dtype)
        try:
            self.nodata = float(str(nod).strip("\x00 ")) if nod is not None else None
        except ValueError:
            self.nodata = None
        keys = _parse_geokeys(gkd, dbl, asc)
        self._geotags = (gkd, dbl, asc)
        if mtx is not None:
            m = list(mtx)
            tr = GeoTransform(m[0], m[1], m[3], m[4], m[5], m[7])
        elif scale is not None and tie is not None:
            sx, sy = scale[0], scale[1]
            i, j, x, y = tie[0], tie[1], tie[3], tie[4]
            tr = GeoTransform(sx, 0.0, x - i * sx, 0.0, -sy, y + j * sy)
        else:
            raise ValueError(f"{self.path} has no georeferencing (not a GeoTIFF?)")
        if keys.get(1025, 1) == 2:  # PixelIsPoint: tie point is a pixel centre
            tr = tr.shifted(-0.5, -0.5)
        self.transform = tr
        pcs, gcs = keys.get(3072), keys.get(2048)
        self.epsg = pcs if pcs and pcs != 32767 else (gcs if gcs and gcs != 32767 else None)
        self.is_geographic = keys.get(1024) == 2
        self.crs_name = f"EPSG:{self.epsg}" if self.epsg else "custom CRS"
        self.band_names = [f"Band {i + 1}" for i in range(self.count)]

    # ----------------------------------------------------------- basics
    def close(self):
        if self._rio is not None:
            self._rio.close()
        self._rio = self._gds = self._data = None

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) for north-up images."""
        x0, y0 = self.transform.to_map(0, 0)
        x1, y1 = self.transform.to_map(self.width, self.height)
        return (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))

    def describe(self) -> str:
        rx, ry = self.transform.res
        return (f"{self.width} x {self.height} px, {self.count} band(s), {self.dtype}, "
                f"pixel {rx:g} x {ry:g}, {self.crs_name}")

    def same_crs(self, other: "RasterImage") -> bool:
        if self._rio is not None and other._rio is not None:
            return self._rio.crs == other._rio.crs
        if self._gds is not None and other._gds is not None:
            if self._srs is None or other._srs is None:
                return self._srs is None and other._srs is None
            return bool(self._srs.IsSame(other._srs))
        if self.epsg and other.epsg:
            return self.epsg == other.epsg
        return self._geotags == other._geotags

    def grid_offset(self, other: "RasterImage") -> tuple[int, int] | None:
        """(drow, dcol) so that pixel (r, c) here is (r+drow, c+dcol) in ``other``.

        None if the two pixel grids do not line up exactly.
        """
        if not self.same_crs(other):
            return None
        t1, t2 = self.transform, other.transform
        if not (abs(t1.a - t2.a) <= 1e-6 * abs(t1.a) and abs(t1.e - t2.e) <= 1e-6 * abs(t1.e)
                and abs(t1.b - t2.b) < 1e-9 and abs(t1.d - t2.d) < 1e-9):
            return None
        col, row = t2.to_pixel(t1.c, t1.f)
        dc, dr = round(float(col)), round(float(row))
        if abs(col - dc) > 1e-3 or abs(row - dr) > 1e-3:
            return None
        return int(dr), int(dc)

    # ------------------------------------------------------------ reading
    def _gdal_masked(self, band, arr, *args, **kw):
        """Apply the GDAL mask band (no-data, alpha, internal masks) to ``arr``."""
        b = self._gds.GetRasterBand(band)
        if b.GetMaskFlags() != 1:  # 1 = GMF_ALL_VALID
            mask = b.GetMaskBand().ReadAsArray(*args, **kw)
            arr[mask == 0] = np.nan
        return arr

    def _read_inside(self, band, row0, col0, nrows, ncols) -> np.ndarray:
        if self._rio is not None:
            from rasterio.windows import Window

            arr = self._rio.read(band, window=Window(col0, row0, ncols, nrows), masked=True)
            return arr.astype(np.float32).filled(np.nan)
        if self._gds is not None:
            arr = self._gds.GetRasterBand(band).ReadAsArray(col0, row0, ncols, nrows)
            arr = np.asarray(arr, dtype=np.float32)
            return self._gdal_masked(band, arr, col0, row0, ncols, nrows)
        arr = self._data[band - 1, row0 : row0 + nrows, col0 : col0 + ncols].astype(np.float32)
        if self.nodata is not None and not np.isnan(self.nodata):
            arr[arr == self.nodata] = np.nan
        return arr

    def read(self, band: int = 1, row0: int = 0, col0: int = 0,
             nrows: int | None = None, ncols: int | None = None) -> np.ndarray:
        """Read a window as float32; no-data and pixels outside the image are NaN."""
        nrows = self.height - row0 if nrows is None else nrows
        ncols = self.width - col0 if ncols is None else ncols
        out = np.full((nrows, ncols), np.nan, np.float32)
        r0, c0 = max(row0, 0), max(col0, 0)
        r1, c1 = min(row0 + nrows, self.height), min(col0 + ncols, self.width)
        if r1 > r0 and c1 > c0:
            out[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = self._read_inside(
                band, r0, c0, r1 - r0, c1 - c0)
        return out

    def read_aligned(self, ref: "RasterImage", band: int, row0: int, col0: int,
                     nrows: int, ncols: int) -> np.ndarray:
        """Read this image on the pixel grid of a window of ``ref``."""
        off = ref.grid_offset(self)
        if off is not None:
            return self.read(band, row0 + off[0], col0 + off[1], nrows, ncols)
        win = ref.transform.shifted(row0, col0)
        if self._gds is not None:
            return self._warp_gdal(ref, band, win, nrows, ncols)
        if self._rio is not None:
            return self._warp_rasterio(ref, band, win, nrows, ncols)
        raise RuntimeError(
            "The two images are on different pixel grids. Install GDAL or rasterio so "
            "image 2 can be resampled automatically, or co-register the images first.")

    def _warp_gdal(self, ref, band, win, nrows, ncols):
        gdal, _ = _module("gdal")
        if not win.is_north_up:
            raise RuntimeError("Resampling onto a rotated grid is not supported.")
        if not ref.crs_wkt or not self.crs_wkt:
            raise RuntimeError("Both images need a coordinate reference system to be resampled.")
        x0, ytop = win.c, win.f
        x1, ybot = x0 + win.a * ncols, ytop + win.e * nrows
        opts = gdal.WarpOptions(format="MEM", outputBounds=(x0, ybot, x1, ytop), width=ncols,
                                height=nrows, dstSRS=ref.crs_wkt, resampleAlg="cubic",
                                outputType=gdal.GDT_Float32, dstNodata=float("nan"))
        out = gdal.Warp("", self._gds, options=opts)
        if out is None:
            raise RuntimeError(f"Resampling image 2 failed: {gdal.GetLastErrorMsg()}")
        arr = np.asarray(out.GetRasterBand(band).ReadAsArray(), dtype=np.float32)
        out = None
        return arr

    def _warp_rasterio(self, ref, band, win, nrows, ncols):
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import Affine
        from rasterio.warp import reproject

        dst = np.full((nrows, ncols), np.nan, np.float32)
        reproject(
            source=rasterio.band(self._rio, band), destination=dst,
            src_transform=self._rio.transform, src_crs=self._rio.crs,
            src_nodata=self._rio.nodata, dst_transform=Affine(*win.as_tuple()),
            dst_crs=ref._rio.crs, dst_nodata=np.nan, resampling=Resampling.cubic)
        return dst

    def overview(self, band: int = 1, max_size: int = 1600):
        """Reduced-resolution copy for display: (array, extent)."""
        step = max(1, math.ceil(max(self.width, self.height) / max_size))
        oh, ow = math.ceil(self.height / step), math.ceil(self.width / step)
        if self._rio is not None:
            from rasterio.enums import Resampling

            arr = self._rio.read(band, out_shape=(oh, ow), resampling=Resampling.average,
                                 masked=True).astype(np.float32).filled(np.nan)
            return arr, self.extent
        if self._gds is not None:
            gdal, _ = _module("gdal")
            b = self._gds.GetRasterBand(band)
            arr = np.asarray(b.ReadAsArray(0, 0, self.width, self.height, buf_xsize=ow,
                                           buf_ysize=oh, resample_alg=gdal.GRIORA_Average),
                             dtype=np.float32)
            arr = self._gdal_masked(band, arr, 0, 0, self.width, self.height,
                                    buf_xsize=ow, buf_ysize=oh)
            return arr, self.extent
        h, w = (self.height // step) * step, (self.width // step) * step
        full = self.read(band, 0, 0, h, w)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            arr = np.nanmean(full.reshape(h // step, step, w // step, step), axis=(1, 3))
        x0, y0 = self.transform.to_map(0, 0)
        x1, y1 = self.transform.to_map(w, h)
        return arr.astype(np.float32), (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))


# --------------------------------------------------------------- writing
def write_geotiff(path: str, bands: list[np.ndarray], names: list[str],
                  transform: GeoTransform, like: RasterImage) -> None:
    """Write float32 bands (NaN = no data) with the CRS of ``like``."""
    data = np.stack([np.asarray(b, dtype=np.float32) for b in bands])
    nb, h, w = data.shape
    if like._gds is not None:
        gdal, _ = _module("gdal")
        ds = gdal.GetDriverByName("GTiff").Create(str(path), w, h, nb, gdal.GDT_Float32,
                                                  options=["COMPRESS=DEFLATE"])
        if ds is None:
            raise IOError(f"Could not create {path}: {gdal.GetLastErrorMsg()}")
        ds.SetGeoTransform(transform.to_gdal())
        if like.crs_wkt:
            ds.SetProjection(like.crs_wkt)
        for i in range(nb):
            b = ds.GetRasterBand(i + 1)
            b.WriteArray(data[i])
            b.SetNoDataValue(float("nan"))
            b.SetDescription(names[i])
        ds.FlushCache()
        ds = None
        return
    if like._rio is not None:
        import rasterio
        from rasterio.transform import Affine

        profile = dict(driver="GTiff", height=h, width=w, count=nb, dtype="float32",
                       crs=like._rio.crs, transform=Affine(*transform.as_tuple()),
                       nodata=float("nan"), compress="deflate")
        with rasterio.open(path, "w", **profile) as dst:
            for i, (b, n) in enumerate(zip(data, names), start=1):
                dst.write(b, i)
                dst.set_band_description(i, n)
        return
    tifffile = _module("tifffile")
    if not transform.is_north_up:
        raise ValueError("Writing rotated grids needs GDAL or rasterio.")
    extratags = [
        (33550, "d", 3, (transform.a, -transform.e, 0.0), True),
        (33922, "d", 6, (0.0, 0.0, 0.0, transform.c, transform.f, 0.0), True),
        (42113, "s", 0, "nan", True),
    ]
    gkd, dbl, asc = like._geotags or (None, None, None)
    if gkd is not None:
        g = [int(x) for x in gkd]
        for k in range(g[3]):  # force PixelIsArea, matching the tie point we write
            if g[4 + 4 * k] == 1025 and g[5 + 4 * k] == 0:
                g[7 + 4 * k] = 1
        extratags.append((34735, "H", len(g), tuple(g), True))
        if dbl is not None:
            extratags.append((34736, "d", len(dbl), tuple(dbl), True))
        if asc is not None:
            extratags.append((34737, "s", 0, asc, True))
    tifffile.imwrite(path, data, photometric="minisblack", planarconfig="separate",
                     extratags=extratags, metadata=None)
