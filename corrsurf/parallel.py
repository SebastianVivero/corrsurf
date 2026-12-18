"""
Run tile matching on several CPU cores with worker processes.

Threads do not help here: most of the per-point work is Python code, which
runs one thread at a time. Separate processes each have their own Python, so
the work scales with the number of cores.

Worker processes are started with the "spawn" method, with the Python
interpreter that ships with QGIS (``pythonw.exe`` on Windows when it exists,
so no console windows appear). While the workers are created,
:class:`_SpawnGuard` hides the settings of the embedding program that would
make "spawn" start the program itself or re-run its main script in every
worker. All workers are
created when the pool starts, under that guard. If the pool cannot be started,
matching falls back to the main process.
"""
from __future__ import annotations

import concurrent.futures as cf
import contextlib
import importlib
import multiprocessing
import os
import shutil
import sys
import threading
import time

# Worker processes: one computation thread each (we already use every core).
if multiprocessing.current_process().name != "MainProcess":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

MAX_WORKERS_WINDOWS = 61  # limit of ProcessPoolExecutor on Windows
_WINDOWS = os.name == "nt"
STARTUP_TIMEOUT = 120.0  # s for the first worker to answer

_LOCK = threading.Lock()
_POOL = None
_POOL_N = 0
_DISABLED_REASON = None  # set when the pool can't be used in this session
_STARTING = None  # pool whose first worker is starting
_GEN = 0  # incremented by shutdown(): a pool still starting is then discarded
_BREAKS = 0  # worker crashes during runs in this session ...
MAX_BREAKS = 2  # ... after which one core is used


class PoolUnavailable(RuntimeError):
    pass


def default_workers() -> int:
    """All logical cores but two (left for QGIS and the operating system)."""
    n = max(1, (os.cpu_count() or 2) - 2)
    return min(n, MAX_WORKERS_WINDOWS) if os.name == "nt" else n


def resolve_workers(n: int) -> int:
    n = default_workers() if not n or n <= 0 else int(n)
    return min(n, MAX_WORKERS_WINDOWS) if os.name == "nt" else n


def python_executable() -> str | None:
    """The Python interpreter to start worker processes with.

    Inside QGIS ``sys.executable`` may be the QGIS program itself or a Python
    path that QGIS set, so the file is checked to exist. On Windows, with a
    graphical parent (QGIS, the CorrSurf window), ``pythonw.exe`` is preferred:
    ``python.exe`` would open a console window for every worker.
    """
    exe = sys.executable or ""
    own = exe if _is_python(exe) and os.path.isfile(exe) else ""
    dirs = []
    for d in (os.path.dirname(exe), sys.exec_prefix, sys.base_exec_prefix):
        if d and not any(_same_path(d, k) for k in dirs):
            dirs.append(d)
    if _WINDOWS:
        if _is_gui_parent():
            for d in dirs:
                w = os.path.join(d, "pythonw.exe")
                if os.path.isfile(w):
                    return w
        cands = [own] + [os.path.join(d, n) for d in dirs for n in ("python.exe", "python3.exe")]
    else:
        ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        cands = [own] + [os.path.join(d, "bin", n) for d in dirs for n in (ver, "python3")]
        cands.append(shutil.which(ver) or "")
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def _is_python(path) -> bool:
    return os.path.basename(path or "").lower().startswith("python")


_MISSING = object()


class _SpawnGuard:
    """While worker processes are created, make "spawn" start ``exe`` with a clean main.

    Inside programs that embed Python (QGIS) three process-wide settings would make
    "spawn" start the wrong program or run the wrong code in every worker:

    - multiprocessing's executable defaults to ``sys.executable``, the QGIS program;
    - a true ``sys.frozen`` (set by some embedders) makes it start ``sys.executable``
      whatever executable was set;
    - ``__main__.__file__`` / ``__main__.__spec__`` make every worker import the main
      script again (for example a script run from the QGIS Python console);
    - on Windows, when ``sys.executable`` differs from ``sys._base_executable``,
      multiprocessing assumes a virtual environment and starts
      ``sys._base_executable`` instead of the chosen interpreter (bpo-35797).
      Inside QGIS that is the QGIS program, so every worker opened a new QGIS.
      This redirect is switched off while the guard is active, unless the base
      program is itself a Python interpreter (a real virtual environment).

    The worker functions live in this package, so the workers never need the main
    module. ``frozen``, the main module and the redirect are restored when the
    guard exits. The
    executable is left set to the Python interpreter: multiprocessing also starts its
    helper processes with it later (the resource tracker on Linux and macOS), and
    starting the embedding program there would open a new QGIS.
    """

    def __init__(self, exe: str | None):
        self.exe = exe

    def __enter__(self):
        from multiprocessing import spawn

        if self.exe:
            spawn.set_executable(self.exe)
        self.mod = sys.modules.get("__main__")
        self.saved_file = self.saved_spec = _MISSING
        if self.mod is not None:
            if getattr(self.mod, "__file__", None) is not None:
                self.saved_file = self.mod.__file__
                del self.mod.__file__
            if getattr(self.mod, "__spec__", None) is not None:
                self.saved_spec = self.mod.__spec__
                self.mod.__spec__ = None
        self.saved_frozen = _MISSING
        if self.exe and getattr(sys, "frozen", False) and not _same_path(self.exe, sys.executable):
            self.saved_frozen = sys.frozen
            sys.frozen = False
        self.win, self.saved_winenv = None, _MISSING
        if self.exe and _WINDOWS and not _is_python(getattr(sys, "_base_executable", "")):
            with contextlib.suppress(Exception):
                self.win = importlib.import_module("multiprocessing.popen_spawn_win32")
                if self.win.WINENV:
                    self.saved_winenv = self.win.WINENV
                    self.win.WINENV = False
        return self

    def __exit__(self, *exc):
        if self.saved_winenv is not _MISSING:
            self.win.WINENV = self.saved_winenv
        if self.saved_frozen is not _MISSING:
            sys.frozen = self.saved_frozen
        if self.mod is not None:
            if self.saved_file is not _MISSING:
                self.mod.__file__ = self.saved_file
            if self.saved_spec is not _MISSING:
                self.mod.__spec__ = self.saved_spec
        return False


def _same_path(a, b) -> bool:
    try:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))
    except (TypeError, ValueError):
        return False


def _host_info() -> str:
    """The parent-side settings that matter for starting workers (for error messages)."""
    mod = sys.modules.get("__main__")
    return (f"program {sys.executable or '?'}; "
            f"base program {getattr(sys, '_base_executable', None) or '?'}; "
            f"frozen {bool(getattr(sys, 'frozen', False))}; "
            f"main file {getattr(mod, '__file__', None) or 'none'}")


def _is_gui_parent() -> bool:
    return "qgis" in sys.modules or "PySide6" in sys.modules


def _ping():
    """Runs in a worker: import the matching code and report what is available."""
    from . import matching as M

    return dict(pid=os.getpid(), python=sys.version.split()[0], executable=sys.executable,
                cv2=M._HAS_CV2, scipy=M.HAS_SCIPY)


_WORKER_READY = False


def _run_tile(payload: dict) -> dict:
    """Worker entry point: match the points of one tile."""
    global _WORKER_READY
    from . import matching as M
    from .tiles import match_tile

    if not _WORKER_READY:
        if M._HAS_CV2:
            with contextlib.suppress(Exception):
                M.cv2.setNumThreads(1)
        _WORKER_READY = True
    return match_tile(**payload)


def get_pool(n: int):
    """Shared process pool with ``n`` workers (created on first use).

    All ``n`` workers are started here, under :class:`_SpawnGuard`, and each one
    reports which interpreter it runs. The lock is not held while they start, so
    :func:`shutdown` (plugin unload) never waits for a slow start.
    """
    global _POOL, _POOL_N, _DISABLED_REASON, _STARTING

    with _LOCK:
        if _DISABLED_REASON:
            raise PoolUnavailable(_DISABLED_REASON)
        if _POOL is not None and _POOL_N == n:
            return _POOL
        _shutdown_locked()
        exe = python_executable()
        if exe is None:
            _DISABLED_REASON = f"no Python interpreter found for worker processes ({_host_info()})"
            raise PoolUnavailable(_DISABLED_REASON)
        gen = _GEN
        pool = None
        try:
            ctx = multiprocessing.get_context("spawn")
            with _SpawnGuard(exe):  # also covers helper processes started with the pool
                pool = cf.ProcessPoolExecutor(max_workers=n, mp_context=ctx)
                pool.corrsurf_exe = exe
                # "spawn" creates a process for each task submitted while none is idle,
                # so one task per worker starts all of them now, inside the guard
                futs = [pool.submit(_ping) for _ in range(n)]
        except Exception as exc:
            _startup_failed(pool, exe, exc)
        _STARTING = pool
    err, infos = None, []
    deadline = time.monotonic() + STARTUP_TIMEOUT
    try:
        for f in futs:
            infos.append(f.result(timeout=max(0.1, deadline - time.monotonic())))
    except Exception as exc:  # broken interpreter, missing modules, timeout ...
        err = exc
    with _LOCK:
        _STARTING = None
        if gen != _GEN:  # shutdown() was called meanwhile
            _kill(pool)
            raise PoolUnavailable("worker processes were stopped")
        if err is None:
            wrong = [i.get("executable") for i in infos
                     if not os.path.basename(i.get("executable") or "").lower().startswith("python")]
            if wrong:
                err = RuntimeError(f"a worker runs {wrong[0]} instead of Python")
        if err is not None:
            _startup_failed(pool, exe, err)
        _POOL, _POOL_N = pool, n
        pool.info = dict(infos[0], executable=exe, workers=n)
        return pool


def _startup_failed(pool, exe, exc):
    """(Lock held.) Clean up after a failed start and switch the pool off for this session."""
    global _DISABLED_REASON
    codes = []
    with contextlib.suppress(Exception):
        procs = (getattr(pool, "_processes", None) or {}).values()
        codes = sorted({p.exitcode for p in procs if p.exitcode is not None})
    if pool is not None:
        _kill(pool)
    first = next((ln.strip() for ln in str(exc).splitlines() if ln.strip()), "")
    _DISABLED_REASON = (f"worker processes could not start ({type(exc).__name__}"
                        + (f": {first}" if first else "") + f"); worker program {exe}"
                        + (f", exit code {', '.join(map(str, codes))}" if codes else "")
                        + f"; {_host_info()}")
    raise PoolUnavailable(_DISABLED_REASON) from exc


def pool_warm(n: int) -> bool:
    return _POOL is not None and _POOL_N == n


def _kill(pool):
    """Stop all worker processes of ``pool`` now (running tiles are abandoned)."""
    try:
        procs = list((getattr(pool, "_processes", None) or {}).values())
    except Exception:
        procs = []
    for p in procs:
        with contextlib.suppress(Exception):
            p.terminate()
    with contextlib.suppress(Exception):
        pool.shutdown(wait=False, cancel_futures=True)
    deadline = time.monotonic() + 3.0
    for p in procs:  # make sure they are gone (SIGKILL; on Windows terminate is already hard)
        with contextlib.suppress(Exception):
            p.join(max(0.0, deadline - time.monotonic()))
            if p.is_alive():
                p.kill()


def _shutdown_locked():
    global _POOL, _POOL_N
    if _POOL is not None:
        _kill(_POOL)
    _POOL, _POOL_N = None, 0


def _discard(pool):
    """Stop the workers of ``pool`` (cancelled or failed run: tiles may still be running)."""
    global _POOL, _POOL_N
    with _LOCK:
        _kill(pool)
        if _POOL is pool:
            _POOL, _POOL_N = None, 0


def shutdown():
    """Stop the worker processes (e.g. when the QGIS plugin is unloaded)."""
    global _DISABLED_REASON, _GEN, _BREAKS
    with _LOCK:
        _GEN += 1
        if _STARTING is not None:
            _kill(_STARTING)
        _shutdown_locked()
        _DISABLED_REASON = None
        _BREAKS = 0


def run_tiles(pool, tiles, make_payload, on_result, cancel=None, max_inflight=None):
    """Submit tiles to the pool (bounded number in flight) and collect results.

    ``make_payload(idx)`` reads the tile and returns the keyword arguments of
    :func:`corrsurf.tiles.match_tile`; ``on_result(idx, result)`` stores it.
    Returns the list of tiles that were not processed (a worker crashed).
    On cancel or error the worker processes are stopped, so no work keeps
    running in the background; the next run starts new ones.
    """
    global _BREAKS, _DISABLED_REASON
    from .pipeline import RunCancelled

    n = getattr(pool, "_max_workers", 4)
    max_inflight = max_inflight or 3 * n
    todo = list(tiles)
    finished = set()
    pos = 0
    pending = {}

    def submit(k):
        payload = make_payload(todo[k])
        try:
            with _SpawnGuard(getattr(pool, "corrsurf_exe", None)):
                fut = pool.submit(_run_tile, payload)
        except RuntimeError as exc:  # pool shut down meanwhile (e.g. plugin unloaded)
            raise cf.process.BrokenProcessPool(str(exc)) from exc
        pending[fut] = k

    complete = False
    try:
        while pos < len(todo) and len(pending) < max_inflight:
            submit(pos)
            pos += 1
        while pending:
            done, _ = cf.wait(list(pending), timeout=0.25, return_when=cf.FIRST_COMPLETED)
            if cancel is not None and cancel.is_set():
                raise RunCancelled()
            for f in done:
                k = pending.pop(f)
                on_result(todo[k], f.result())
                finished.add(k)
                if pos < len(todo):
                    submit(pos)
                    pos += 1
        complete = True
    except cf.process.BrokenProcessPool:
        if cancel is not None and cancel.is_set():
            raise RunCancelled() from None
        with _LOCK:
            _BREAKS += 1
            if _BREAKS >= MAX_BREAKS:
                _DISABLED_REASON = "worker processes stopped unexpectedly twice in this session"
        return [todo[k] for k in range(len(todo)) if k not in finished]
    finally:
        if not complete:
            for f in pending:
                f.cancel()
            _discard(pool)
    return []
