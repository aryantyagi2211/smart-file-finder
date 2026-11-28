from types import SimpleNamespace

from app.main import SmartFileFinderApp
from indexing.background_mode import (
    FULL_MODE,
    GENTLE_MODE,
    IndexingLoadController,
)


class _FakeProcess:
    def __init__(self):
        self.priority = 0

    def nice(self, value=None):
        if value is not None:
            self.priority = value
        return self.priority


class _FakePsutil:
    Error = OSError
    BELOW_NORMAL_PRIORITY_CLASS = 10

    def __init__(self, cpu_values=None, available=3_000_000_000):
        self.process = _FakeProcess()
        self.cpu_values = list(cpu_values or [20])
        self.available = available

    def Process(self, _pid):
        return self.process

    def cpu_count(self, logical=True):
        assert logical
        return 8

    def virtual_memory(self):
        return SimpleNamespace(available=self.available)

    def cpu_percent(self, interval=None):
        assert interval is None
        return self.cpu_values.pop(0) if len(self.cpu_values) > 1 else self.cpu_values[0]


class _FakeCuda:
    def __init__(self):
        self.fractions = []

    def is_available(self):
        return True

    def set_per_process_memory_fraction(self, value):
        self.fractions.append(value)


class _FakeTorch:
    def __init__(self):
        self.threads = 12
        self.cuda = _FakeCuda()

    def get_num_threads(self):
        return self.threads

    def set_num_threads(self, count):
        self.threads = count


def test_gentle_mode_lowers_and_restores_process_and_torch_limits():
    psutil = _FakePsutil()
    torch = _FakeTorch()

    with IndexingLoadController(
        mode=GENTLE_MODE,
        psutil_module=psutil,
        torch_module=torch,
        sleep=lambda _seconds: None,
    ):
        assert psutil.process.priority == psutil.BELOW_NORMAL_PRIORITY_CLASS
        assert torch.threads == 4
        assert torch.cuda.fractions == [0.75]

    assert psutil.process.priority == 0
    assert torch.threads == 12
    assert torch.cuda.fractions == [0.75, 1.0]


def test_gentle_mode_pauses_after_sustained_high_cpu_then_resumes():
    psutil = _FakePsutil(cpu_values=[90, 90, 20])
    torch = _FakeTorch()
    clock = [0.0]
    statuses = []
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    controller = IndexingLoadController(
        mode=GENTLE_MODE,
        status_callback=statuses.append,
        psutil_module=psutil,
        torch_module=torch,
        sleep=sleep,
        monotonic=lambda: clock[0],
    )
    with controller:
        controller.before_file()
        clock[0] = 5.0
        controller.before_file()
        controller.after_file()

    assert statuses == [
        "Paused: your PC is busy",
        "Indexing resumed",
    ]
    assert sleeps == [1, 0.2]


def test_full_mode_skips_gentle_resource_limits():
    class ForbiddenDependency:
        def __getattr__(self, _name):
            raise AssertionError("full mode must not read resource controls")

    controller = IndexingLoadController(
        mode=FULL_MODE,
        psutil_module=ForbiddenDependency(),
        torch_module=ForbiddenDependency(),
        sleep=lambda _seconds: (_ for _ in ()).throw(
            AssertionError("full mode must not sleep")
        ),
    )
    with controller:
        controller.before_file()
        controller.after_file()


def test_background_mode_tray_action_persists_mode():
    class FakeAction:
        def setText(self, text):
            self.text = text

    app = object.__new__(SmartFileFinderApp)
    app.background_mode_action = FakeAction()
    app._save_voice_setting = lambda key, value: saved.append((key, value))
    saved = []

    app._on_background_mode_toggled(False)
    assert app._background_mode == FULL_MODE
    assert app.background_mode_action.text == "Background mode: Full"

    app._on_background_mode_toggled(True)
    assert app._background_mode == GENTLE_MODE
    assert saved == [
        ("background_mode", "full"),
        ("background_mode", "gentle"),
    ]
