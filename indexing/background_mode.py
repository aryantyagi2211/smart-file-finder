"""Resource controls for indexing work that runs outside the UI thread."""

import os
import time

from app_paths import get_config_path
from observability.logger import log

GENTLE_MODE = "gentle"
FULL_MODE = "full"
LOW_MEMORY_BYTES = 2_000_000_000
HIGH_CPU_PERCENT = 85
HIGH_CPU_DURATION_SECONDS = 5
BETWEEN_FILE_DELAY_SECONDS = 0.2
GPU_MEMORY_FRACTION = 0.75


def normalize_background_mode(mode):
    value = str(mode or GENTLE_MODE).strip().lower()
    return value if value in {GENTLE_MODE, FULL_MODE} else GENTLE_MODE


def get_background_mode(settings_path=None):
    path = settings_path or get_config_path("settings.json")
    try:
        import json

        with open(path, encoding="utf-8-sig") as settings_file:
            return normalize_background_mode(
                json.load(settings_file).get("background_mode", GENTLE_MODE)
            )
    except (OSError, ValueError) as error:
        log(f"WARNING: Could not read background mode setting: {error}")
        return GENTLE_MODE


class IndexingLoadController:
    def __init__(
        self,
        mode=None,
        status_callback=None,
        psutil_module=None,
        torch_module=None,
        sleep=time.sleep,
        monotonic=time.monotonic,
    ):
        self.mode = normalize_background_mode(
            get_background_mode() if mode is None else mode
        )
        self.status_callback = status_callback
        self._psutil = psutil_module
        self._torch = torch_module
        self._sleep = sleep
        self._monotonic = monotonic
        self._process = None
        self._original_priority = None
        self._original_torch_threads = None
        self._gpu_fraction_limited = False
        self._high_cpu_since = None
        self._paused = False

    def __enter__(self):
        if self.mode == FULL_MODE:
            return self
        self._configure_process_priority()
        self._configure_torch_threads_and_gpu()
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        if self.mode == FULL_MODE:
            return False
        self._restore_torch_threads()
        self._restore_gpu_memory_fraction()
        self._restore_process_priority()
        return False

    def _psutil_module(self):
        if self._psutil is None:
            import psutil

            self._psutil = psutil
        return self._psutil

    def _torch_module(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _configure_process_priority(self):
        try:
            psutil = self._psutil_module()
        except ImportError as error:
            log(f"WARNING: Could not lower indexing process priority: {error}")
            return
        try:
            self._process = psutil.Process(os.getpid())
            self._original_priority = self._process.nice()
            below_normal = getattr(
                psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10
            )
            self._process.nice(below_normal)
        except (
            OSError,
            RuntimeError,
            getattr(psutil, "Error", OSError),
        ) as error:
            log(f"WARNING: Could not lower indexing process priority: {error}")

    def _configure_torch_threads_and_gpu(self):
        try:
            torch = self._torch_module()
            if hasattr(torch, "get_num_threads") and hasattr(
                torch, "set_num_threads"
            ):
                self._original_torch_threads = torch.get_num_threads()
                try:
                    psutil = self._psutil_module()
                    logical_cores = psutil.cpu_count(logical=True)
                except ImportError:
                    logical_cores = None
                except (
                    OSError,
                    RuntimeError,
                    getattr(psutil, "Error", OSError),
                ):
                    logical_cores = None
                logical_cores = logical_cores or os.cpu_count() or 1
                torch.set_num_threads(max(1, logical_cores // 2))
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(
                    GPU_MEMORY_FRACTION
                )
                self._gpu_fraction_limited = True
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            log(f"WARNING: Could not configure gentle indexing resources: {error}")

    def _restore_torch_threads(self):
        if self._original_torch_threads is None or self._torch is None:
            return
        try:
            self._torch.set_num_threads(self._original_torch_threads)
        except (OSError, RuntimeError, ValueError) as error:
            log(f"WARNING: Could not restore CPU thread limit: {error}")

    def _restore_gpu_memory_fraction(self):
        if not self._gpu_fraction_limited or self._torch is None:
            return
        try:
            self._torch.cuda.set_per_process_memory_fraction(1.0)
        except (OSError, RuntimeError, ValueError) as error:
            log(f"WARNING: Could not restore GPU memory limit: {error}")

    def _restore_process_priority(self):
        if self._process is None or self._original_priority is None:
            return
        try:
            self._process.nice(self._original_priority)
        except (
            OSError,
            RuntimeError,
            getattr(self._psutil, "Error", OSError),
        ) as error:
            log(f"WARNING: Could not restore process priority: {error}")

    def _set_paused(self, paused):
        if self._paused == paused:
            return
        self._paused = paused
        if paused:
            message = "Paused: your PC is busy"
            log(message)
            if self.status_callback is not None:
                self.status_callback(message)
        else:
            log("Indexing resumed: your PC is available")
            if self.status_callback is not None:
                self.status_callback("Indexing resumed")

    def before_file(self):
        if self.mode == FULL_MODE:
            return
        try:
            psutil = self._psutil_module()
        except ImportError as error:
            log(f"WARNING: Could not check system load before indexing: {error}")
            return
        while True:
            now = self._monotonic()
            try:
                available_memory = psutil.virtual_memory().available
                cpu_percent = psutil.cpu_percent(interval=None)
            except (
                OSError,
                RuntimeError,
                getattr(psutil, "Error", OSError),
            ) as error:
                log(f"WARNING: Could not check system load before indexing: {error}")
                return

            if cpu_percent > HIGH_CPU_PERCENT:
                if self._high_cpu_since is None:
                    self._high_cpu_since = now
            else:
                self._high_cpu_since = None

            memory_busy = available_memory < LOW_MEMORY_BYTES
            cpu_busy = (
                self._high_cpu_since is not None
                and now - self._high_cpu_since >= HIGH_CPU_DURATION_SECONDS
            )
            busy = memory_busy or cpu_busy
            self._set_paused(busy)
            if not busy:
                return
            self._sleep(1)

    def after_file(self):
        if self.mode == GENTLE_MODE:
            self._sleep(BETWEEN_FILE_DELAY_SECONDS)
