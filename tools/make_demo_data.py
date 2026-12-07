"""
Create a synthetic image pair of a flowing valley glacier for trying CorrSurf.

Writes two 10 m GeoTIFFs (UTM 32N) with dates in their names, and the true
displacement field (``demo_truth.npz``) for checking the results:

    python tools/make_demo_data.py [output_folder]

Image 2 is image 1 deformed by a known flow field (up to ~9 px = 90 m/yr), with
a brightness/contrast change, sensor noise, a cast-shadow band and a patch of
fresh snow where the surface cannot be matched. A third file holds image 2
misregistered by a known Helmert transformation (shift, scale, rotation) for
trying the co-registration.
"""
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

N = 1200
RES = 10.0
X0, Y0 = 400000.0, 5110000.0
EPSG = 32632
DATE1, DATE2 = "20200801", "20210804"
# misregistration of the extra image 2: shift x, y [m] at the image centre, scale, rotation [deg]
MISREG = (23.0, -14.0, 1.0004, 0.03)


def texture(rng, n):
    t = np.zeros((n, n))
    for sigma, amp in [(1.0, 0.35), (2.5, 0.6), (6, 0.8), (20, 1.0), (60, 1.2)]:
        f = gaussian_filter(rng.normal(size=(n, n)), sigma)
        t += amp * f / f.std()
    return t


def glacier_geometry(n):
    rr, cc = np.mgrid[0:n, 0:n].astype(float)
    yc = 600 + 150 * np.sin(cc / 300.0)
    slope = 150 / 300.0 * np.cos(cc / 300.0)  # d yc / d x
    half = 150 - 0.06 * cc
    d = np.abs(rr - yc) / half
    along = np.clip((cc - 80) / 120.0, 0, 1) * np.clip((1120 - cc) / 200.0, 0, 1)
    inside = (d < 1) & (cc > 80) & (cc < 1120)
    speed = np.where(inside, 9.0 * (1 - d**2) * along, 0.0)  # px per interval
    norm = np.hypot(1, slope)
    dx = speed / norm  # flows towards +x (east), following the valley
    dy = speed * slope / norm
    return dx, dy, inside


def write(path, arr, gdal_nodata=None):
    from corrsurf.raster import backend_available
    if backend_available("rasterio"):
        import rasterio
        from rasterio.transform import from_origin
        with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                           count=1, dtype=arr.dtype, crs=f"EPSG:{EPSG}",
                           transform=from_origin(X0, Y0, RES, RES), compress="deflate") as ds:
            ds.write(arr, 1)
        return
    import tifffile
    geokeys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, EPSG)
    tifffile.imwrite(path, arr, photometric="minisblack", metadata=None, extratags=[
        (33550, "d", 3, (RES, RES, 0.0), True),
        (33922, "d", 6, (0.0, 0.0, 0.0, X0, Y0, 0.0), True),
        (34735, "H", len(geokeys), geokeys, True),
    ])


def main(out="demo_data"):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(42)
    m = N + 40  # margin so the warp never samples outside
    base = texture(rng, m)
    dx, dy, inside = glacier_geometry(N)
    rr, cc = np.mgrid[0:N, 0:N].astype(float)
    img1 = base[20:20 + N, 20:20 + N]
    # Image 2 shows the surface moved by (dx, dy): I2(p) = I1(p - d(p))
    img2 = map_coordinates(base, [rr + 20 - dy, cc + 20 - dx], order=3, mode="reflect")

    def to_dn(a, gain, offset):
        return a * 900 * gain + 6000 + offset

    ice = 2500 * gaussian_filter(inside.astype(float), 3)  # brighter ice; outline is static
    i1 = to_dn(img1, 1.0, 0) + ice + rng.normal(0, 40, (N, N))
    i2 = to_dn(img2, 0.8, 900) + 0.8 * ice + rng.normal(0, 60, (N, N))
    shadow = np.clip((np.abs(cc - (rr * 0.6 + 380)) < 70) * 1.0, 0, 1)
    i2 = i2 * (1 - 0.55 * gaussian_filter(shadow, 6))  # cast shadow band in image 2
    snow = np.hypot(rr - 520, cc - 900) < 70  # fresh snow: texture gone
    i2[snow] = 11000 + rng.normal(0, 30, int(snow.sum()))
    p1 = os.path.join(out, f"demo_glacier_{DATE1}.tif")
    p2 = os.path.join(out, f"demo_glacier_{DATE2}.tif")
    write(p1, np.clip(i1, 0, 65535).astype(np.uint16))
    write(p2, np.clip(i2, 0, 65535).astype(np.uint16))
    # True displacement of the feature that starts at pixel q (image 1):
    # solve p = q + d(p) by fixed-point iteration.
    tx, ty = dx.copy(), dy.copy()
    for _ in range(6):
        tx = map_coordinates(dx, [rr + ty, cc + tx], order=1, mode="nearest")
        ty = map_coordinates(dy, [rr + ty, cc + tx], order=1, mode="nearest")
    np.savez_compressed(os.path.join(out, "demo_truth.npz"), dx=tx.astype(np.float32),
                        dy=ty.astype(np.float32), glacier=inside, snow=snow,
                        misregistration=np.array(MISREG))
    # The same image 2, but misregistered by a Helmert transformation (start -> end):
    # shift at the image centre, scale and rotation (counter-clockwise, degrees).
    sx, sy, scale, rot = MISREG
    xc, yc = X0 + RES * N / 2, Y0 - RES * N / 2
    th = np.radians(rot)
    xq, yq = X0 + (cc + 0.5) * RES, Y0 - (rr + 0.5) * RES  # end-system pixel centres
    U, V = xq - xc - sx, yq - yc - sy  # inverse transformation
    xs = xc + (np.cos(th) * U + np.sin(th) * V) / scale
    ys = yc + (-np.sin(th) * U + np.cos(th) * V) / scale
    col, row = (xs - X0) / RES - 0.5, (Y0 - ys) / RES - 0.5
    i2m = map_coordinates(i2, [row, col], order=3, mode="nearest")
    p3 = os.path.join(out, f"demo_glacier_{DATE2}_misregistered.tif")
    write(p3, np.clip(i2m, 0, 65535).astype(np.uint16))
    print("Wrote", p1, ",", p2, "and", p3)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo_data")
