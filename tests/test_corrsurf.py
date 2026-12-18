"""
Tests on synthetic data with known displacements.

Run with ``pytest`` or simply ``python tests/test_corrsurf.py``.
"""
import os
import sys
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as nd_shift

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from corrsurf import matching as M  # noqa: E402
from corrsurf.export import GRID_BANDS, export_all  # noqa: E402
from corrsurf.pipeline import DEFAULT_MIN_PEAK, Project, Settings  # noqa: E402
from corrsurf.raster import RasterImage, date_from_filename  # noqa: E402

_DEMO = {}


def _texture(seed=0, n=300):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(n, n)) * 0.4 + gaussian_filter(rng.normal(size=(n, n)), 2) * 4
    return (t * 300 + 5000).astype(np.float32), rng


def _demo():
    """Synthetic glacier pair (created once per session)."""
    if not _DEMO:
        import make_demo_data

        d = tempfile.mkdtemp(prefix="corrsurf_test_")
        make_demo_data.main(d)
        _DEMO.update(dir=d, im1=os.path.join(d, "demo_glacier_20200801.tif"),
                     im2=os.path.join(d, "demo_glacier_20210804.tif"),
                     truth=np.load(os.path.join(d, "demo_truth.npz")))
    return _DEMO


# ----------------------------------------------------------------- matching
def test_subpixel_shift_all_methods():
    base, rng = _texture()
    for method, sub, tol in (("NCC", "gaussian", 0.1), ("NCC", "quadratic2d", 0.1),
                             ("OC", "gaussian", 0.1), ("PC", "gaussian", 0.1)):
        errs = []
        for _ in range(15):
            d = rng.uniform(-5, 5, 2)
            img2 = nd_shift(base, d, order=3, mode="nearest") * 0.7 + 800
            img2 += rng.normal(0, 20, img2.shape)
            p1, p2 = M.prepare(base, method), M.prepare(img2, method)
            r = M.match_point(p1, p2, 150, 150, method, 31, 61, sub)
            assert r.flag == M.OK, (method, r)
            errs.append([r.dy - d[0], r.dx - d[1]])
        rmse = float(np.sqrt(np.mean(np.square(errs))))
        print(f"    {method} {sub}: rmse {rmse:.3f} px")
        assert rmse < tol, (method, sub, rmse)


def test_intensity_interpolation():
    """Bi-cubic intensity interpolation (Debella-Gilo & Kaab 2011): error near 1/(k*sqrt(12))."""
    rng = np.random.default_rng(5)
    base = (gaussian_filter(rng.normal(size=(300, 300)), 1.5) * 1000 + 5000).astype(np.float32)
    for method, k, tol in (("NCC", 10, 0.04), ("NCC", 16, 0.03), ("OC", 10, 0.045)):
        errs = []
        for _ in range(12):
            d = rng.uniform(-4, 4, 2)
            img2 = nd_shift(base, d, order=3, mode="nearest").astype(np.float32)
            r = M.match_point(M.prepare(base, method), M.prepare(img2, method), 150, 150, method,
                              31, 61, "intensity", raw1=base, raw2=img2, upsample=k)
            assert r.flag == M.OK
            errs.append([r.dy - d[0], r.dx - d[1]])
        rmse = float(np.sqrt(np.mean(np.square(errs))))
        print(f"    intensity {method} k={k}: rmse {rmse:.3f} px")
        assert rmse < tol, (method, k, rmse)
    # Keys kernel reproduces linear ramps exactly
    w = M._upsample_matrix(3, 3, 4)
    assert np.allclose(w @ np.arange(2.0, 13.0), 7 + np.arange(-12, 13) / 4)


def test_ncc_fft_matches_opencv():
    base, _ = _texture(1)
    t, s = base[100:131, 100:131], base[80:161, 80:161]
    a = M.ncc_surface(t, s, use_cv2=True)
    b = M.ncc_surface(t, s, use_cv2=False)
    assert np.abs(a - b).max() < 1e-4


def test_flags():
    base, _ = _texture(2)
    flat = np.full_like(base, 100.0)
    assert M.match_point(flat, base, 150, 150, "NCC", 31, 61).flag == M.NOTEXTURE
    assert M.match_point(base, base, 10, 10, "NCC", 31, 61).flag == M.NODATA
    holes = base.copy()
    holes[150, 150] = np.nan
    assert M.match_point(holes, base, 150, 150, "NCC", 31, 61).flag == M.NODATA
    big = nd_shift(base, (0, 20), order=1, mode="nearest")  # beyond +/-15 px search range
    r = M.match_point(base, big, 150, 150, "NCC", 31, 61)
    assert r.flag == M.EDGE or r.peak < 0.6


def test_dates_from_names():
    assert str(date_from_filename("S2A_MSIL1C_20200815T102031_N0209.tif")) == "2020-08-15"
    assert str(date_from_filename("LC08_L1TP_195028_20200812_20200821_02_T1_B8.TIF")) == "2020-08-12"
    assert str(date_from_filename("ortho_2019-07-03.tif")) == "2019-07-03"
    assert date_from_filename("image_123456.tif") is None


# ----------------------------------------------------------------- pipeline
def _run(method, **kw):
    demo = _demo()
    base = dict(image1=demo["im1"], image2=demo["im2"], method=method, block_size=31,
                search_size=41 if method == "PC" else 61, grid_spacing=20,
                min_peak=DEFAULT_MIN_PEAK[method], date1="2020-08-01", date2="2021-08-04")
    base.update(kw)
    s = Settings(**base)
    prj = Project(s)
    assert prj.open_from_settings() == []
    return prj, prj.run()


def _errors(res):
    t = _demo()["truth"]
    rr, cc = np.meshgrid(res.rows, res.cols, indexing="ij")
    err = np.hypot(res.dx - t["dx"][rr, cc], res.dy - t["dy"][rr, cc])
    return err, t["glacier"][rr, cc], t["snow"][rr, cc]


def test_pipeline_accuracy_oc_pc_ncc():
    for method, kw in (("OC", {}), ("PC", {}), ("NCC", dict(prefilter="highpass", highpass_sigma=4)),
                       ("NCC", dict(prefilter="highpass", highpass_sigma=4, subpixel="intensity"))):
        prj, res = _run(method, **kw)
        err, glacier, snow = _errors(res)
        v = res.valid
        assert v[glacier].mean() > 0.9, method
        assert np.sqrt(np.mean(err[v & glacier] ** 2)) < 0.3, method
        assert np.sqrt(np.mean(err[v & ~glacier] ** 2)) < 0.1, method
        assert v[snow].mean() < 0.1, method  # decorrelated patch is rejected
        assert res.dt_years and abs(res.dt_years - 368 / 365.25) < 1e-9
        prj.close()


def test_aoi_exports_and_settings():
    demo = _demo()
    aoi = [[402000, 5106000], [410000, 5106000], [410000, 5101000], [402000, 5101000]]
    prj, res = _run("OC", aoi=aoi)
    assert (res.flag != M.NOT_PROCESSED).sum() == 1000
    out = os.path.join(demo["dir"], "out", "run")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    files = export_all(res, out, prj.image1)
    assert all(os.path.getsize(f) > 0 for f in files)
    g = RasterImage(out + "_grid.tif")
    assert (g.width, g.height, g.count) == (res.shape[1], res.shape[0], len(GRID_BANDS))
    x, y = g.transform.to_map(0.5, 0.5)
    assert abs(x - res.x[0, 0]) < 1e-6 and abs(y - res.y[0, 0]) < 1e-6
    np.testing.assert_allclose(g.read(1), np.where(res.valid, res.east, np.nan), rtol=1e-5)
    g.close()
    prj.settings.save(out + "_settings.json")
    assert Settings.load(out + "_settings.json") == prj.settings
    # Refiltering changes flags without re-matching
    prj.settings.min_peak = 0.9
    prj.refilter()
    assert prj.results.valid.sum() < res.raw_flag.size
    prj.close()


def test_displacement_limits():
    prj, res = _run("OC")
    err, glacier, snow = _errors(res)
    d = np.hypot(res.dx, res.dy)
    base = res.flag.copy()
    lo = float(np.nanpercentile(d[res.valid & glacier], 10))  # ~0.8 px; stable ground < 0.2 px
    prj.settings.min_displacement_px = lo
    prj.refilter()
    f = prj.results.flag
    small = f == M.TOOSMALL
    assert small.any() and (d[small] < lo).all()
    assert (base[small] == M.OK).all()  # only points that passed every other filter
    assert small[~glacier & (base == M.OK)].mean() > 0.99  # valid stable ground is hidden
    # applied after the median test: the outliers do not change
    np.testing.assert_array_equal(f == M.OUTLIER, base == M.OUTLIER)
    assert M.FLAG_NAMES[M.TOOSMALL] == "displacement too small"
    hi = float(np.nanpercentile(d[res.valid & glacier], 50))
    prj.settings.min_displacement_px = 0.0
    prj.settings.max_displacement_px = hi
    prj.refilter()
    big = prj.results.flag == M.TOOLARGE
    assert big.any() and (d[big] > hi).all() and not (prj.results.flag == M.TOOSMALL).any()
    prj.close()


def test_azimuth_range():
    from corrsurf.pipeline import azimuth_in_range

    az = np.array([0.0, 10, 59, 61, 90, 180, 299, 301, 359.9])
    assert azimuth_in_range(az, 300, 60).tolist() == [1, 1, 1, 0, 0, 0, 0, 1, 1]  # through north
    assert azimuth_in_range(az, 90, 180).tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0]
    assert azimuth_in_range(az, 0, 360).all()
    prj, res = _run("OC")
    base = res.flag.copy()
    moving = (base == M.OK) & (res.displacement > 5.0)  # m; stable ground < 2 m
    main = float(np.median(res.azimuth[moving]))  # main flow direction of the demo glacier
    lo, hi = (main - 30) % 360, (main + 30) % 360
    prj.settings.min_displacement_px = 0.5
    prj.settings.azimuth_filter, prj.settings.azimuth_min, prj.settings.azimuth_max = True, lo, hi
    prj.refilter()
    f = prj.results.flag
    off = f == M.AZIMUTH
    assert (base[off] == M.OK).all() and not azimuth_in_range(res.azimuth[off], lo, hi).any()
    assert azimuth_in_range(res.azimuth[f == M.OK], lo, hi).all()
    assert (f[moving] == M.OK).mean() > 0.8  # the glacier flow passes
    np.testing.assert_array_equal(f == M.OUTLIER, base == M.OUTLIER)  # after the median test
    prj.settings.azimuth_min, prj.settings.azimuth_max = (main + 150) % 360, (main + 210) % 360
    prj.refilter()  # the opposite direction: hardly any glacier point passes
    assert (prj.results.flag[moving] == M.OK).mean() < 0.05
    prj.close()


def test_coregistration_helmert():
    """Recover a known shift/scale/rotation from stable ground and remove it."""
    demo = _demo()
    sx, sy, scale, rot = demo["truth"]["misregistration"]
    top = [[400200, 5109800], [411800, 5109800], [411800, 5107400], [400200, 5107400]]
    bot = [[400200, 5100400], [411800, 5100400], [411800, 5098200], [400200, 5098200]]
    s = Settings(image1=demo["im1"], image2=os.path.join(demo["dir"], "demo_glacier_20210804_misregistered.tif"),
                 method="OC", search_size=61, min_peak=0.15, coreg_aoi=[top, bot], coreg_method="OC",
                 coreg_block=31, coreg_search=41, coreg_min_peak=0.15)
    prj = Project(s)
    prj.open_from_settings()
    err0, glacier, _ = _errors(prj.run())
    cr = prj.coregister()
    t = cr.transform
    assert abs(t.scale - scale) < 1e-4 and abs(t.rotation_deg - rot) < 5e-3, cr.summary()
    xc, yc, th = 406000.0, 5104000.0, np.radians(rot)
    for x, y in ((400500.0, 5109500.0), (411500.0, 5098500.0), (406000.0, 5104000.0)):
        X, Y = x - xc, y - yc
        tx_ = xc + sx + scale * (np.cos(th) * X - np.sin(th) * Y)
        ty_ = yc + sy + scale * (np.sin(th) * X + np.cos(th) * Y)
        px, py = t.apply(x, y)
        assert np.hypot(px - tx_, py - ty_) < 1.0  # m (0.1 px)
    assert "Scale start system -> end system" in cr.report()
    s.coreg_enabled, s.coreg_transform = True, t.to_dict()
    res = prj.run()
    err, glacier, _ = _errors(res)
    v = res.valid
    assert np.sqrt(np.nanmean(err0[res.valid & ~glacier] ** 2)) > 2.0  # misregistered: ~2.7 px
    assert np.sqrt(np.mean(err[v & ~glacier] ** 2)) < 0.15
    assert np.sqrt(np.mean(err[v & glacier] ** 2)) < 0.3
    prj.close()


def test_back_matching():
    prj, res = _run("NCC", back_matching=True, back_tolerance=0.5, median_filter=False, min_peak=0.5)
    err, _, _ = _errors(res)
    _, res0 = _run("NCC", median_filter=False, min_peak=0.5)
    err0, _, _ = _errors(res0)
    assert (res.flag == M.BACKMATCH).any()
    assert (err[res.valid] > 1).sum() < 0.5 * (err0[res0.valid] > 1).sum()
    ok = res.raw_flag == M.OK
    assert np.nanmedian(res.back_error[ok]) < 0.1
    prj.close()


# -------------------------------------------------------------- performance
def test_worker_processes_match_serial():
    """Worker processes on several cores give exactly the serial results."""
    from corrsurf import parallel

    _, r1 = _run("OC", workers=1, back_matching=True)
    _, r2 = _run("OC", workers=2, back_matching=True)
    assert any("2 CPU processes" in n for n in r2.notes), r2.notes
    assert np.array_equal(r1.raw_flag, r2.raw_flag)
    for a, b in ((r1.dx, r2.dx), (r1.dy, r2.dy), (r1.peak, r2.peak), (r1.back_error, r2.back_error)):
        assert np.allclose(a, b, equal_nan=True, atol=1e-6)
    parallel.shutdown()


def test_worker_processes_fall_back_to_serial():
    from corrsurf import parallel

    for attr, value, expect in (("python_executable", lambda: None, "no Python interpreter"),
                                ("STARTUP_TIMEOUT", 1e-4, "could not start")):
        parallel.shutdown()
        orig = getattr(parallel, attr)
        setattr(parallel, attr, value)
        try:
            _, res = _run("NCC", workers=2)
        finally:
            setattr(parallel, attr, orig)
            parallel.shutdown()  # also forgets the failure
        assert any(expect in n for n in res.notes), res.notes
        assert res.valid.sum() > 1000


def test_windows_worker_program_inside_qgis():
    """On Windows inside QGIS: pythonw.exe is chosen and the venv redirect is switched off."""
    import types

    from corrsurf import parallel as P

    root = tempfile.mkdtemp()
    qgis_bin, py_home = os.path.join(root, "bin"), os.path.join(root, "apps", "Python312")
    os.makedirs(qgis_bin)
    os.makedirs(py_home)
    for f in (os.path.join(qgis_bin, "python3.exe"), os.path.join(qgis_bin, "qgis-bin.exe"),
              os.path.join(py_home, "pythonw.exe"), os.path.join(py_home, "python.exe")):
        open(f, "w").close()
    fake = types.ModuleType("multiprocessing.popen_spawn_win32")
    fake.WINENV = True  # sys.executable (python3.exe) != sys._base_executable (qgis-bin.exe)
    saved = dict(win=P._WINDOWS, exe=sys.executable, prefix=sys.exec_prefix,
                 base_prefix=sys.base_exec_prefix, base=getattr(sys, "_base_executable", None),
                 qgis=sys.modules.get("qgis"), mod=sys.modules.get(fake.__name__))
    try:
        P._WINDOWS = True
        sys.executable = os.path.join(qgis_bin, "python3.exe")  # what QGIS reports
        sys._base_executable = os.path.join(qgis_bin, "qgis-bin.exe")
        sys.exec_prefix = sys.base_exec_prefix = py_home
        sys.modules["qgis"] = types.ModuleType("qgis")
        sys.modules[fake.__name__] = fake
        exe = P.python_executable()
        assert exe == os.path.join(py_home, "pythonw.exe"), exe  # no console windows
        with P._SpawnGuard(exe):
            assert fake.WINENV is False  # spawn starts exe, not the QGIS program
        assert fake.WINENV is True
        assert "base program " + sys._base_executable in P._host_info()
        os.remove(os.path.join(py_home, "pythonw.exe"))  # no pythonw: use a Python that exists
        assert P.python_executable() == sys.executable
        sys._base_executable = os.path.join(root, "base", "python.exe")  # a real venv
        with P._SpawnGuard(sys.executable):
            assert fake.WINENV is True  # left alone
    finally:
        P._WINDOWS = saved["win"]
        sys.executable, sys.exec_prefix = saved["exe"], saved["prefix"]
        sys.base_exec_prefix, sys._base_executable = saved["base_prefix"], saved["base"]
        for name, mod in (("qgis", saved["qgis"]), (fake.__name__, saved["mod"])):
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_gpu_batched_code_matches_cpu():
    """The batched GPU code, run with NumPy, reproduces the per-point CPU path."""
    from corrsurf import gpu
    from corrsurf import tiles as T

    a, rng = _texture(3, 260)
    b = nd_shift(a, (1.3, -2.6), order=3, mode="nearest").astype(np.float32)
    b += rng.normal(0, 3, b.shape).astype(np.float32)
    b[200:215, 40:60] = np.nan  # no-data patch
    g = np.arange(30, 231, 9)
    rr, cc = (v.ravel() for v in np.meshgrid(g, g, indexing="ij"))
    off = rng.integers(-1, 2, (2, rr.size))
    for method, sub, back in (("NCC", "gaussian", True), ("OC", "quadratic2d", False),
                              ("PC", "parabolic", True), ("NCC", "intensity", False)):
        kw = dict(a=a, b=b, r=rr, c=cc, off_r=off[0], off_c=off[1], method=method, block=21,
                  search=41 if method == "PC" else 45, subpixel=sub, upsample=8, back=back)
        cpu = T.match_tile(**kw)
        for budget in (gpu.POINT_BUDGET, 64 * (45 ** 2 + 21 ** 2) * 13):  # one batch, many
            gpu.POINT_BUDGET, saved = budget, gpu.POINT_BUDGET
            try:
                bat = gpu.match_tile_batched(np, dtype=np.float32, **kw)
            finally:
                gpu.POINT_BUDGET = saved
            assert np.array_equal(cpu["flag"], bat["flag"]), method
            ok = cpu["flag"] == M.OK
            assert ok.sum() > 0.8 * rr.size
            assert np.max(np.abs(cpu["dx"][ok] - bat["dx"][ok])) < 1e-3
            assert np.max(np.abs(cpu["dy"][ok] - bat["dy"][ok])) < 1e-3
            assert np.max(np.abs(cpu["peak"][ok] - bat["peak"][ok])) < 1e-4
            if back:
                cb, gb = cpu["back_error"], bat["back_error"]
                assert np.array_equal(np.isnan(cb), np.isnan(gb))
                fin = np.isfinite(cb)
                assert np.max(np.abs(cb[fin] - gb[fin])) < 1e-3


def test_gpu_falls_back_to_cpu():
    from corrsurf import gpu

    if gpu.available()[0]:  # a real GPU: compare it with the CPU
        _, rc = _run("NCC", workers=1)
        _, rg = _run("NCC", compute="gpu")
        assert np.mean(rc.raw_flag == rg.raw_flag) > 0.999
        return
    _, res = _run("NCC", compute="gpu", workers=1)
    assert any("GPU not available" in n for n in res.notes), res.notes
    assert res.valid.sum() > 1000
    assert "pip install" in gpu.install_hint()


def _numpy_as_cupy():
    """A stand-in for CuPy that runs the GPU code with NumPy (no GPU needed)."""
    import types

    cp = types.ModuleType("numpy_as_cupy")
    cp.__dict__["__getattr__"] = lambda name: getattr(np, name)

    class _Device:
        id = 0

        def synchronize(self):
            pass

    rt = types.SimpleNamespace(getDeviceCount=lambda: 1,
                               getDeviceProperties=lambda i: {"name": b"NumPy", "totalGlobalMem": 0})
    cp.cuda = types.SimpleNamespace(Device=_Device, runtime=rt)
    cp.get_default_memory_pool = lambda: types.SimpleNamespace(free_all_blocks=lambda: None)
    return cp


def test_cancel_stops_worker_processes():
    import threading

    from corrsurf import parallel
    from corrsurf.pipeline import RunCancelled

    demo = _demo()
    s = Settings(image1=demo["im1"], image2=demo["im2"], method="OC", block_size=31,
                 search_size=61, grid_spacing=6, workers=2)
    prj = Project(s)
    prj.open_from_settings()
    stop, procs = threading.Event(), []

    def progress(done, total):
        if parallel._POOL is not None and not procs:
            procs.extend(parallel._POOL._processes.values())
        stop.set()

    try:
        prj.run(progress=progress, cancel=stop)
        raise AssertionError("not cancelled")
    except RunCancelled:
        pass
    assert parallel._POOL is None and procs

    def gone(p):
        p.join(10)
        if p.exitcode is not None or os.name == "nt":
            return not p.is_alive()
        try:  # reaped elsewhere: is_alive() can't tell, ask the system
            with open(f"/proc/{p.pid}/status") as f:
                return "zombie" in f.read()
        except OSError:
            return True

    assert all(gone(p) for p in procs)
    prj.settings.grid_spacing = 20  # the next run starts new workers
    res = prj.run()
    assert any("2 CPU processes" in n for n in res.notes), res.notes
    parallel.shutdown()
    prj.close()


def test_gpu_path_progress_and_cancel():
    """GPU dispatch in the pipeline (NumPy stand-in for CuPy): results, progress, cancel."""
    import threading

    from corrsurf import gpu
    from corrsurf.pipeline import RunCancelled

    saved = gpu._CP, gpu._CP_ERR, gpu.POINT_BUDGET
    gpu._CP, gpu._CP_ERR = _numpy_as_cupy(), None
    gpu.POINT_BUDGET = 64 * (61 ** 2 + 31 ** 2) * 200  # 200 points per batch
    try:
        _, rc = _run("NCC", workers=1)
        prj, rg = _run("NCC", compute="gpu")
        assert any(n.startswith("GPU: NumPy") for n in rg.notes), rg.notes
        assert np.array_equal(rc.raw_flag, rg.raw_flag)
        ok = rc.raw_flag == M.OK
        assert np.max(np.abs(rc.dx[ok] - rg.dx[ok])) < 1e-3
        calls, stop = [], threading.Event()

        def progress(done, total):
            calls.append(done)
            if len(calls) == 3:
                stop.set()

        try:
            prj.run(progress=progress, cancel=stop)
            raise AssertionError("not cancelled")
        except RunCancelled:
            pass
        assert calls[:3] == [200, 400, 600]  # per batch, inside one tile
        prj.close()
    finally:
        gpu._CP, gpu._CP_ERR, gpu.POINT_BUDGET = saved


def test_broken_optional_module_is_quiet():
    """A module built for NumPy 1.x (imported under NumPy 2) must not reach sys.excepthook
    (QGIS shows that as an error dialog), even with sys.stderr = None as in QGIS on Windows."""
    d = tempfile.mkdtemp(prefix="corrsurf_badmod_")
    with open(os.path.join(d, "numpy1_extension.py"), "w") as f:
        f.write(
            "import sys\n"
            "try:  # what import_array() of a NumPy-1.x extension does\n"
            "    import numpy.core._multiarray_umath as _m\n"
            "    _m._ARRAY_API\n"
            "    raise ImportError('A module that was compiled using NumPy 1.x cannot be run')\n"
            "except Exception:\n"
            "    sys.excepthook(*sys.exc_info())  # PyErr_Print()\n"
            "    raise ImportError('numpy.core.multiarray failed to import')\n")
    calls = []
    hook, err = sys.excepthook, sys.stderr
    sys.path.insert(0, d)
    sys.excepthook, sys.stderr = (lambda *a: calls.append(a)), None
    try:
        assert M.quiet_import("numpy1_extension") is None
        assert M.quiet_import("module_that_does_not_exist") is None
    finally:
        sys.excepthook, sys.stderr = hook, err
        sys.path.remove(d)
    assert calls == []
    assert "NumPy 1.x" in M.IMPORT_PROBLEMS["numpy1_extension"]
    assert "module_that_does_not_exist" not in M.IMPORT_PROBLEMS  # missing is not a problem


def test_cupy_install_command_keeps_numpy():
    from corrsurf import gpu

    cmd = gpu.install_command()
    assert f'"numpy=={np.__version__}"' in cmd
    assert ("<14" in cmd) == (int(np.__version__.split(".")[0]) < 2)


def test_cuda12_libraries_are_found_next_to_cuda13():
    """Windows: CUDA_PATH points to CUDA 13, CUDA 12 is installed too, or comes from pip."""
    from corrsurf import gpu

    root = tempfile.mkdtemp(prefix="corrsurf_cuda_")

    def touch(*parts):
        path = os.path.join(root, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        return path

    pf = os.path.join(root, "Program Files")
    tk = os.path.join(pf, "NVIDIA GPU Computing Toolkit", "CUDA")
    touch("Program Files", "NVIDIA GPU Computing Toolkit", "CUDA", "v13.0", "bin", "x64",
          "nvrtc64_130_0.dll")
    touch("Program Files", "NVIDIA GPU Computing Toolkit", "CUDA", "v12.6", "bin", gpu.NVRTC12)
    site = os.path.join(root, "site-packages")
    touch("site-packages", "nvidia", "cufft", "bin", "cufft64_11.dll")
    touch("site-packages", "nvidia", "cuda_runtime", "include", "cuda_runtime.h")
    env = {"CUDA_PATH": os.path.join(tk, "v13.0"), "CUDA_PATH_V13_0": os.path.join(tk, "v13.0"),
           "CUDA_PATH_V12_6": os.path.join(tk, "v12.6"), "ProgramFiles": pf}
    pip_dirs, toolkits, runtime = gpu.find_cuda12([site], env)
    assert toolkits == [os.path.join(tk, "v12.6")]
    assert pip_dirs == [os.path.join(site, "nvidia", "cufft", "bin")]
    assert runtime == os.path.join(site, "nvidia", "cuda_runtime")

    # the whole set-up (as on Windows) picks CUDA 12 and restores nothing else
    saved = dict(os.environ), list(sys.path), gpu._IS_WINDOWS
    try:
        os.environ.update(env)
        sys.path.insert(0, site)
        gpu._IS_WINDOWS = True
        gpu.CUDA_NOTES.clear()
        gpu._prepare_windows_cuda()
        assert os.environ["CUDA_PATH"] == os.path.join(tk, "v12.6"), gpu.CUDA_NOTES
        assert os.environ["PATH"].startswith(os.path.join(tk, "v12.6", "bin"))
        # only pip packages (no CUDA 12 Toolkit): CUDA_PATH -> the pip runtime (headers)
        os.environ.pop("CUDA_PATH_V12_6")
        os.environ["ProgramFiles"] = os.path.join(root, "nothing")
        os.environ["CUDA_PATH"] = os.path.join(tk, "v13.0")
        gpu.CUDA_NOTES.clear()
        gpu._prepare_windows_cuda()
        assert os.environ["CUDA_PATH"] == runtime, gpu.CUDA_NOTES
    finally:
        os.environ.clear()
        os.environ.update(saved[0])
        sys.path[:] = saved[1]
        gpu._IS_WINDOWS = saved[2]
        gpu.CUDA_NOTES.clear()
    assert "nvidia-cuda-nvrtc-cu12" in gpu.cuda_hint("CuPy failed to load nvrtc64_120_0.dll")
    assert gpu.cuda_hint("out of memory") == ""


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
