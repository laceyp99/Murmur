"""Settings microphone test: metering, lifecycle, and the recorder's ready stream."""

import numpy as np
import pytest

from src.input_devices import InputBackendState
from src.microphone_test import (
    METER_FLOOR_DBFS,
    METER_SEGMENTS,
    TEST_SECONDS,
    MeterBallistics,
    MicrophoneTest,
    lit_segments,
    segment_zone,
    to_dbfs,
)


class FakeStream:
    def __init__(self, start_error=None, **kwargs):
        self.kwargs = kwargs
        self.start_error = start_error
        self.active = False
        self.closed = False

    def start(self):
        if self.start_error is not None:
            raise self.start_error
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True
        self.active = False

    def feed(self, *samples):
        block = np.array(samples, dtype=np.float32).reshape(-1, 1)
        self.kwargs["callback"](block, len(samples), None, None)


class FakeBackend:
    def __init__(self):
        self.default = type("Default", (), {"device": (0, -1)})()
        self.devices = [
            {"name": "Laptop", "hostapi": 0, "max_input_channels": 1},
            {"name": "Headset", "hostapi": 0, "max_input_channels": 1},
        ]
        self.start_errors = {}
        self.streams = []
        self.refreshes = 0

    def query_hostapis(self):
        return [{"name": "WASAPI"}]

    def query_devices(self):
        return self.devices

    def InputStream(self, **kwargs):  # noqa: N802 - mirror sounddevice's API
        stream = FakeStream(self.start_errors.get(kwargs["device"]), **kwargs)
        self.streams.append(stream)
        return stream

    def _terminate(self):
        pass

    def _initialize(self):
        self.refreshes += 1


class FakeRecorder:
    def __init__(self):
        self.recording = False
        self.events = []

    def run_while_idle(self, action):
        if self.recording:
            return None
        self.events.append("release ready")
        return action()

    def prepare(self):
        self.events.append("prepare")
        return True

    def is_recording(self):
        return self.recording


HEADSET = {"name": "Headset", "hostapi": "WASAPI"}


@pytest.fixture
def backend(monkeypatch):
    backend = FakeBackend()
    state = InputBackendState(backend)
    monkeypatch.setattr("src.microphone_test.input_backend", state)
    monkeypatch.setattr("src.input_devices.input_backend", state)
    return backend


@pytest.fixture
def clock():
    return [100.0]


def make_test(backend, clock, recorder=None):
    recorder = recorder or FakeRecorder()
    test = MicrophoneTest(
        recorder,
        backend=backend,
        clock=lambda: clock[0],
        run_in_background=lambda action: action(),
    )
    return test, recorder


def test_meter_lights_faint_noise_and_colors_only_the_loud_end():
    assert lit_segments(to_dbfs(0.0)) == 0
    assert lit_segments(-58.0) == 1  # faint room noise still shows
    assert lit_segments(-54.0) == 2  # exactly two 3 dB segments
    assert lit_segments(to_dbfs(1.0)) == METER_SEGMENTS
    zones = [segment_zone(index) for index in range(METER_SEGMENTS)]
    assert zones == ["green"] * 11 + ["yellow"] * 6 + ["red"] * 3


def test_meter_rises_at_once_and_falls_within_about_300_ms():
    meter = MeterBallistics()
    assert meter.update(-6.0, now=0.0) == -6.0
    assert meter.update(METER_FLOOR_DBFS, now=0.1) == pytest.approx(-26.0)
    assert meter.update(METER_FLOOR_DBFS, now=0.4) == METER_FLOOR_DBFS


def test_test_releases_ready_stream_meters_peak_and_rewarms_on_stop(backend, clock):
    test, recorder = make_test(backend, clock)

    selection = test.start(HEADSET)

    assert selection.device.name == "Headset"
    assert selection.reason == "preferred"
    stream = backend.streams[-1]
    stream.feed(0.1, -0.5, 0.25)
    reading = test.poll()
    assert reading.running
    assert reading.peak_dbfs == pytest.approx(to_dbfs(0.5))
    assert test.poll().peak_dbfs == METER_FLOOR_DBFS  # each poll starts fresh

    test.stop()

    assert stream.closed
    assert recorder.events == ["release ready", "prepare"]
    assert not test.poll().running


def test_failed_preferred_input_meters_the_fallback(backend, clock):
    backend.start_errors[1] = OSError("busy")
    test, _ = make_test(backend, clock)

    selection = test.start(HEADSET)

    assert selection.device.name == "Laptop"
    assert selection.reason == "preferred_open_failed"
    assert test.poll().running


def test_no_openable_input_raises_and_restores_ready_stream(backend, clock):
    backend.start_errors = {0: OSError("busy"), 1: OSError("busy")}
    test, recorder = make_test(backend, clock)

    with pytest.raises(OSError, match="busy"):
        test.start(HEADSET)

    assert recorder.events == ["release ready", "prepare"]
    assert not test.poll().running


def test_device_change_restarts_without_rewarming_between(backend, clock):
    test, recorder = make_test(backend, clock)
    test.start(None)
    first = backend.streams[-1]
    clock[0] += TEST_SECONDS - 1

    test.start(HEADSET)

    assert first.closed
    assert "prepare" not in recorder.events
    clock[0] += TEST_SECONDS - 1
    assert test.poll().running  # the restart got a fresh 30 s


def test_test_ends_after_30_seconds(backend, clock):
    test, recorder = make_test(backend, clock)
    test.start(None)
    clock[0] += TEST_SECONDS

    reading = test.poll()

    assert not reading.running
    assert not reading.disconnected
    assert backend.streams[-1].closed
    assert recorder.events[-1] == "prepare"


def test_disconnect_stops_and_refreshes_device_list(backend, clock):
    test, recorder = make_test(backend, clock)
    test.start(HEADSET)
    backend.streams[-1].active = False

    reading = test.poll()

    assert reading == type(reading)(running=False, disconnected=True)
    assert backend.refreshes == 1
    assert recorder.events[-1] == "prepare"


def test_dictation_stop_leaves_the_ready_stream_to_the_recorder(backend, clock):
    test, recorder = make_test(backend, clock)
    test.start(None)

    test.stop(resume=False)

    assert backend.streams[-1].closed
    assert "prepare" not in recorder.events
    test.stop()
    assert "prepare" not in recorder.events  # nothing left to resume


def test_test_cannot_start_while_recording(backend, clock):
    recorder = FakeRecorder()
    recorder.recording = True
    test, _ = make_test(backend, clock, recorder)

    assert test.start(None) is None
    assert backend.streams == []
    assert test.capture_active()
