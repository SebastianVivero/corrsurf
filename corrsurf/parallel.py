"""
Run tile matching on several CPU cores with worker processes.

Threads do not help here: most of the per-point work is Python code, which
runs one thread at a time. Separate processes each have their own Python, so
the work scales with the number of cores.

Worker processes are started with the "spawn" method. Inside QGIS
``sys.executable`` is the QGIS program, so the Python interpreter that ships
with QGIS is located and used instead (``pythonw.exe`` on Windows, so no
console windows appear). If the pool cannot be started, matching falls back
to the main process.
"""
from __future__ import annotations

import concurrent.futures as cf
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
    """The Python interpreter to start worker processes with."""
    exe = sys.executable or ""
    base = os.path.basename(exe).lower()
    if base.startswith("python"):
        if os.name == "nt" and base == "python.exe":
            w = os.path.join(os.path.dirname(exe), "pythonw.exe")
            if _is_gui_parent() and os.path.isfile(w):
                return w
        return exe
    cands = []
    dirs = [sys.exec_prefix, sys.base_exec_prefix, os.path.dirname(exe)]
    if os.name == "nt":
        for d in dirs:
            cands += [os.path.join(d, "pythonw.exe"), os.path.join(d, "python.exe")]
    else:
        ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        for d in dirs:
            cands += [os.path.join(d, "bin", ver), os.path.join(d, "bin", "python3")]
        cands.append(shutil.which(ver) or "")
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


class _SafeMain:
    """While worker processes start, hide a ``__main__.__file__`` that is not a real
    script (embedded interpreters such as QGIS, interactive sessions); otherwise
    "spawn" would try to re-run it in every worker."""

    def __enter__(self):
        self.mod = sys.modules.get("__main__")
        self.saved = None
        f = getattr(self.mod, "__file__", None)
        if self.mod is not None and f is not None and not (
                os.path.isfile(f) and f.endswith((".py", ".pyw"))):
            self.saved = f
            del self.mod.__file__
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            self.mod.__file__ = self.saved
        return False


def _is_gui_parent() -> bool:
    return "qgis" in sys.modules or "PySide6" in sys.modules


def _ping():
    """Runs in a worker: import the matching code and report what is available."""
    from . import matching as M

    return dict(pid=os.getpid(), python=sys.version.split()[0], cv2=M._HAS_CV2,
                scipy=M.HAS_SCIPY)


_WORKER_READY = False


def _run_tile(payload: dict) -> dict:
    """Worker entry point: match the points of one tile."""
    global _WORKER_READY
    from . import matching as M
    from .tiles import match_tile

    if not _WORKER_READY:
        if M._HAS_CV2:
            try:
                M.cv2.setNumThreads(1)
            except Exception:
                pass
        _WORKER_READY = True
    return match_tile(**payload)


def get_pool(n: int):
    """Shared process pool with ``n`` workers (created on first use).

    The lock is not held while the first worker starts, so :func:`shutdown`
    (plugin unload) never waits for a slow start.
    """
    global _POOL, _POOL_N, _DISABLED_REASON, _STARTING
    from multiprocessing import spawn

    with _LOCK:
        if _DISABLED_REASON:
            raise PoolUnavailable(_DISABLED_REASON)
        if _POOL is not None and _POOL_N == n:
            return _POOL
        _shutdown_locked()
        exe = python_executable()
        if exe is None:
            _DISABLED_REASON = "no Python interpreter found for worker processes"
            raise PoolUnavailable(_DISABLED_REASON)
        gen = _GEN
        prev_exe = spawn.get_executable()
        pool = None
        try:
            ctx = multiprocessing.get_context("spawn")
            ctx.set_executable(exe)  # note: global setting of multiprocessing
            pool = cf.ProcessPoolExecutor(max_workers=n, mp_context=ctx)
            with _SafeMain():
                fut = pool.submit(_ping)
        except Exception as exc:
            _startup_failed(pool, prev_exe, exc)
        _STARTING = pool
    err = info = None
    try:
        info = fut.result(timeout=STARTUP_TIMEOUT)
    except Exception as exc:  # broken interpreter, missing modules, timeout ...
        err = exc
    with _LOCK:
        _STARTING = None
        if gen != _GEN:  # shutdown() was called meanwhile
            _kill(pool)
            raise PoolUnavailable("worker processes were stopped")
        if err is not None:
            _startup_failed(pool, prev_exe, err)
        _POOL, _POOL_N = pool, n
        pool.info = dict(info, executable=exe, workers=n)
        return pool


def _startup_failed(pool, prev_exe, exc):
    """(Lock held.) Clean up after a failed start and switch the pool off for this session."""
    global _DISABLED_REASON
    from multiprocessing import spawn

    if pool is not None:
        _kill(pool)
    try:
        spawn.set_executable(prev_exe)
    except Exception:
        pass
    first = next((ln.strip() for ln in str(exc).splitlines() if ln.strip()), "")
    _DISABLED_REASON = (f"worker processes could not start ({type(exc).__name__}"
                        + (f": {first}" if first else "") + ")")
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
        try:
            p.terminate()
        except Exception:
            pass
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    deadline = time.monotonic() + 3.0
    for p in procs:  # make sure they are gone (SIGKILL; on Windows terminate is already hard)
        try:
            p.join(max(0.0, deadline - time.monotonic()))
            if p.is_alive():
                p.kill()
        except Exception:
            pass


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
            with _SafeMain():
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
