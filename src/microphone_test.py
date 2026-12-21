"""Meter a microphone from Settings without recording or keeping its audio."""

from __future__ import annotations

import contextlib
import math
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

import numpy as np

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

from . import diagnostics
from .input_devices import (
    InputSelection,
    input_backend,
    input_status,
    open_input_stream,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_T = TypeVar("_T")

TEST_SECONDS = 30.0
TEST_SAMPLE_RATE = 16000
TEST_BLOCK_SECONDS = 0.05

# The meter spans -60 to 0 dBFS (decibels below the loudest value the input
# can carry) in 3 dB segments.
METER_FLOOR_DBFS = -60.0
METER_SEGMENTS = 20
# 11 green, 6 yellow, and 3 red segments.
YELLOW_FROM_DBFS = -27.0
RED_FROM_DBFS = -9.0
# Scale labels, sparse at the bottom and dense near the top like a mixer.
METER_SCALE_DBFS = (-60, -48, -36, -27, -18, -9, -6, -3, 0)
# Fast enough to cross the whole meter in 300 ms.
FALL_DB_PER_SECOND = 200.0

Zone = Literal["green", "yellow", "red"]


def to_dbfs(peak: float) -> float:
    """Convert a 0..1 sample peak to dBFS, clamped to the meter's range."""
    if peak <= 0:
        return METER_FLOOR_DBFS
    return min(0.0, max(METER_FLOOR_DBFS, 20 * math.log10(peak)))


def meter_fraction(dbfs: float) -> float:
    """Return how far along the meter ``dbfs`` sits, from 0 to 1."""
    fraction = (dbfs - METER_FLOOR_DBFS) / -METER_FLOOR_DBFS
    return min(1.0, max(0.0, fraction))


def lit_segments(dbfs: float) -> int:
    """Light any segment the level reaches, so faint noise still shows."""
    # Round first so a level exactly on a boundary does not light the next one.
    return math.ceil(round(meter_fraction(dbfs) * METER_SEGMENTS, 6))


def segment_zone(index: int) -> Zone:
    """Color a segment by the loudest level it represents."""
    top = METER_FLOOR_DBFS + (index + 1) * (-METER_FLOOR_DBFS / METER_SEGMENTS)
    if top > RED_FROM_DBFS:
        return "red"
    if top > YELLOW_FROM_DBFS:
        return "yellow"
    return "green"


class MeterBallistics:
    """Rise instantly to a new peak, then fall back smoothly."""

    def __init__(self) -> None:
        self.level = METER_FLOOR_DBFS
        self._updated: float | None = None

    def update(self, peak_dbfs: float, now: float) -> float:
        elapsed = 0.0 if self._updated is None else max(0.0, now - self._updated)
        self._updated = now
        fallen = self.level - elapsed * FALL_DB_PER_SECOND
        self.level = max(peak_dbfs, fallen, METER_FLOOR_DBFS)
        return self.level


class IdleRecorder(Protocol):
    def run_while_idle(self, action: Callable[[], _T]) -> _T | None: ...

    def prepare(self) -> bool: ...

    def is_recording(self) -> bool: ...


class _InputStream(Protocol):
    @property
    def active(self) -> bool: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class MeterReading:
    running: bool
    peak_dbfs: float = METER_FLOOR_DBFS
    disconnected: bool = False


def _start_daemon(action: Callable[[], object]) -> None:
    threading.Thread(target=action, daemon=True).start()


class MicrophoneTest:
    """Own one short-lived metering stream on behalf of Settings.

    The recorder's idle "ready" stream is released for the whole test and
    re-warmed afterwards. Audio only updates a peak value; no block is kept.
    """

    def __init__(
        self,
        recorder: IdleRecorder,
        *,
        # The sounddevice module, or a stand-in with the same calls in tests.
        backend: Any = None,
        clock: Callable[[], float] = time.monotonic,
        run_in_background: Callable[[Callable[[], object]], None] = _start_daemon,
    ) -> None:
        self._recorder = recorder
        self._backend = backend
        self._clock = clock
        self._run_in_background = run_in_background
        self._lock = threading.Lock()
        self._stream: _InputStream | None = None
        self._peak = 0.0
        self._deadline = 0.0
        self._ready_paused = False

    def capture_active(self) -> bool:
        return self._recorder.is_recording()

    def start(self, preference: dict[str, str] | None) -> InputSelection | None:
        """Meter ``preference`` for a fresh 30 s, or return None while recording.

        Raises when no input can be opened. A running test is replaced.
        """
        self._close_stream()
        try:
            return self._recorder.run_while_idle(lambda: self._open(preference))
        except Exception:
            self.stop()
            raise

    def stop(self, *, resume: bool = True) -> None:
        """End the test. ``resume`` re-warms the recorder's ready stream."""
        self._close_stream()
        with self._lock:
            paused, self._ready_paused = self._ready_paused, False
        if paused and resume:
            # prepare() waits for the first callback; keep it off the UI thread.
            self._run_in_background(self._recorder.prepare)

    def poll(self) -> MeterReading:
        """Return the loudest sample since the last poll, or why the test ended."""
        with self._lock:
            if self._stream is None:
                # Idle Settings polls often; skip the shared PortAudio lock.
                return MeterReading(running=False)
        with input_backend.lock:
            with self._lock:
                stream = self._stream
                if stream is None:
                    return MeterReading(running=False)
                peak, self._peak = self._peak, 0.0
                expired = self._clock() >= self._deadline
            try:
                active = bool(stream.active)
            except Exception as exc:
                diagnostics.debug("Could not check the test microphone.", exception=exc)
                active = False
            if not active:
                # Refresh the device list once this stream closes.
                input_backend.mark_stale()
        if not active or expired:
            self.stop()
            return MeterReading(running=False, disconnected=not active)
        return MeterReading(running=True, peak_dbfs=to_dbfs(peak))

    def _open(self, preference: dict[str, str] | None) -> InputSelection:
        with self._lock:
            # Set first: run_while_idle has already released the ready stream.
            self._ready_paused = True
        backend = sd if self._backend is None else self._backend
        if backend is None:
            raise RuntimeError("sounddevice/PortAudio is unavailable")

        def make_stream(**kwargs: object) -> _InputStream:
            return backend.InputStream(callback=self._on_audio, **kwargs)

        with input_backend.lock:
            input_backend.refresh_if_pending()
            stream, selection = open_input_stream(
                preference,
                make_stream,
                backend=backend,
                samplerate=TEST_SAMPLE_RATE,
                channels=1,
                dtype=np.float32,
                blocksize=int(TEST_SAMPLE_RATE * TEST_BLOCK_SECONDS),
            )
            input_backend.stream_opened()
            with self._lock:
                self._stream = stream
                self._peak = 0.0
                self._deadline = self._clock() + TEST_SECONDS
        return selection

    def _on_audio(
        self, indata: np.ndarray, _frames: int, _time: object, _status: object
    ) -> None:
        peak = float(np.max(np.abs(indata))) if indata.size else 0.0
        with self._lock:
            self._peak = max(self._peak, peak)

    def _close_stream(self) -> None:
        with input_backend.lock:
            # Never stop a stream while holding the lock its callback takes.
            with self._lock:
                stream, self._stream = self._stream, None
            if stream is None:
                return
            with contextlib.suppress(Exception):
                stream.stop()
            with contextlib.suppress(Exception):
                stream.close()
            try:
                input_backend.stream_closed()
            except Exception as exc:
                diagnostics.warning("Microphone refresh failed.", exception=exc)
                input_status.set_error(f"Microphone refresh failed: {exc}")
