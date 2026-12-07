"""Background jobs with the QGIS task manager."""
from __future__ import annotations

import threading
import traceback

from qgis.core import QgsTask

from .engine.pipeline import Project, RunCancelled

# Running tasks are kept alive here until they finish, even if the dock that
# started them is closed (plugin unload/reload) in the meantime.
_RUNNING = set()


class MatchTask(QgsTask):
    """Runs grid matching (``job="run"``) or the stable-ground co-registration
    (``job="coreg"``) in a worker thread.

    The task opens its own copies of the rasters, so the GUI can keep reading
    them (point inspector) while it runs. ``on_done(task)`` is called in the
    main thread when the task ends (successfully, cancelled or failed);
    ``task.results`` then holds a ``Results`` or a ``CoregResult``.
    """

    def __init__(self, settings, on_done, job: str = "run"):
        title = "CorrSurf: co-registration" if job == "coreg" else "CorrSurf: image matching"
        super().__init__(title)
        self.settings = settings
        self.on_done = on_done
        self.job = job
        self.results = None
        self.error = None
        self.cancelled = False
        self._stop = threading.Event()
        _RUNNING.add(self)

    def _progress(self, done, total):
        if self.isCanceled():
            self._stop.set()
        self.setProgress(100.0 * done / max(total, 1))

    def run(self):
        prj = None
        try:
            prj = Project(self.settings)
            prj.open_from_settings()
            if self.job == "coreg":
                self.results = prj.coregister(progress=self._progress, cancel=self._stop)
            else:
                self.results = prj.run(progress=self._progress, cancel=self._stop)
            return True
        except RunCancelled:
            self.cancelled = True
            return False
        except Exception:  # report every error to the GUI
            self.error = traceback.format_exc()
            return False
        finally:
            if prj is not None:
                prj.close()

    def cancel(self):
        self._stop.set()
        super().cancel()

    def finished(self, result):
        _RUNNING.discard(self)
        if not result and self.error is None:
            self.cancelled = True
        self.on_done(self)


class CallTask(QgsTask):
    """Runs ``fn()`` in a worker thread (e.g. the GPU test); ``on_done(task)`` is
    called in the main thread with ``task.results`` or ``task.error`` set."""

    def __init__(self, title: str, fn, on_done):
        super().__init__(title)
        self.fn = fn
        self.on_done = on_done
        self.results = None
        self.error = None
        _RUNNING.add(self)

    def run(self):
        try:
            self.results = self.fn()
            return True
        except Exception:
            self.error = traceback.format_exc()
            return False

    def finished(self, result):
        _RUNNING.discard(self)
        self.on_done(self)
