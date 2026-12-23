"""
Audio recording functionality for murmur.
"""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeVar

import numpy as np

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

from . import diagnostics
from .config import Config, get_config
from .input_devices import (
    input_backend,
    input_status,
    open_input_stream,
    resolve_input_device,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from sounddevice import CallbackFlags, InputStream

DEFAULT_MAX_RECORDING_DURATION = 300
_STALL_SECONDS = 3.0  # About 30 missing 100 ms blocks, even in silence.

_T = TypeVar("_T")


class _CallbackTime(Protocol):
    inputBufferAdcTime: float  # noqa: N815 - PortAudio field name


@dataclass
class _CallbackState:
    lock: threading.RLock = field(default_factory=threading.RLock)
    buffered: list[
        tuple[np.ndarray, int, _CallbackTime | None, CallbackFlags | None]
    ] = field(default_factory=list)
    ready: bool = False


@dataclass
class AudioData:
    """Container for recorded audio data."""

    audio: np.ndarray
    sample_rate: int
    duration: float
    input_overflowed: bool = False


class AudioRecorder:
    """Records audio from the microphone."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()
        self._keep_microphone_ready = bool(
            self.config.get("keep_microphone_ready", False)
        )
        self.sample_rate = self.config.get("sample_rate", 16000)
        self.max_recording_duration = self._parse_max_recording_duration(
            self.config.get("max_recording_duration", DEFAULT_MAX_RECORDING_DURATION)
        )
        self._max_recording_samples = max(
            1, int(self.sample_rate * self.max_recording_duration)
        )

        self._recording = False
        self._audio_data = []
        self._lock = threading.RLock()
        self._stream: InputStream | None = None
        self._recording_start: float | None = None
        self._block_callback: Callable[[np.ndarray], None] | None = None
        self._on_block_callback_error: Callable[[Exception], None] | None = None
        self._on_recording_limit: Callable[[float], None] | None = None
        self._block_callback_failed = False
        self._recording_limit_reached = False
        self._on_capture_error: Callable[[str], None] | None = None
        self._on_capture_start: Callable[[], None] | None = None
        self._capture_error_reported = False
        self._input_overflowed = False
        self._lifecycle_lock = threading.RLock()
        self._closed = False
        self._first_callback = threading.Event()
        self._last_callback = 0.0
        self._recovery_started: float | None = None
        self._last_progress = 0.0
        self._trimmed_blocks = 0
        self._selection = None
        self._activation_time = None
        self._prepare_timeout = 3.0

    def _keep_ready(self) -> bool:
        return self._keep_microphone_ready

    def prepare(self) -> bool:
        """Warm the optional idle input, waiting for actual microphone callbacks."""
        with self._lifecycle_lock:
            if self._closed or not self._keep_ready():
                return False
            try:
                self._start_recording(preparing=True)
                ready = self._first_callback.wait(self._prepare_timeout)
                if (
                    not ready
                    or self._closed
                    or self._stream is None
                    or not self._stream.active
                ):
                    self._release_stream()
                    self._report_readiness_failure()
                    return False
                return True
            except Exception:
                with contextlib.suppress(Exception):
                    self._release_stream()
                self._report_readiness_failure()
                return False

    def _report_readiness_failure(self) -> None:
        if not self._closed:
            message = "Microphone readiness failed; microphone will open on demand."
            input_status.set_error(message)
            diagnostics.warning(message)

    def close(self) -> None:
        """Permanently release this recorder, including its idle microphone."""
        self._closed = True
        self._first_callback.set()
        with self._lifecycle_lock:
            with self._lock:
                self._recording = False
            self._release_stream()

    def _release_stream(self) -> None:
        with input_backend.lock:
            stream, self._stream = self._stream, None
            self._selection = None
            self._first_callback.clear()
            if input_status.get_status().error is None:
                input_status.clear_active()
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.stop()
                with contextlib.suppress(Exception):
                    stream.close()
                input_backend.stream_closed()

    def _reuse_ready_stream(self) -> bool:
        with input_backend.lock:
            # After capture failure there is no idle watcher. The hotkey can
            # also beat the fallback watcher's next device check.
            if (
                (self._stream is None or self._preferred_missing())
                and self.config.get("microphone", None)
                and input_backend.input_added()
            ):
                diagnostics.debug(
                    "Input added. Refreshing before microphone selection."
                )
                input_backend.mark_stale()
            if self._stream is None:
                return False
            gap = time.monotonic() - self._last_callback
            if gap >= _STALL_SECONDS:
                diagnostics.warning(
                    "Idle microphone callbacks stalled. Refreshing input.",
                    elapsed_s=gap,
                )
                input_backend.mark_stale()
            try:
                valid = (
                    self._keep_ready()
                    and self._first_callback.is_set()
                    and not input_backend.refresh_pending
                    and self._stream.active
                    and self._selection
                    == resolve_input_device(
                        self.config.get("microphone", None), backend=sd
                    )
                )
            except Exception as exc:
                diagnostics.debug(
                    "Could not validate the idle microphone.", exception=exc
                )
                valid = False
            if not valid:
                self._release_stream()
            return valid

    def _parse_max_recording_duration(self, raw_duration: str | float | None) -> float:
        """Return a positive recording limit, falling back to the default."""
        if raw_duration is None:
            return DEFAULT_MAX_RECORDING_DURATION
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError):
            return DEFAULT_MAX_RECORDING_DURATION

        if duration <= 0:
            return DEFAULT_MAX_RECORDING_DURATION

        return duration

    def set_block_callback(
        self,
        callback: Callable[[np.ndarray], None] | None,
        *,
        replay_buffered: bool = False,
    ) -> None:
        """Attach live VAD, optionally replaying early audio before fresh blocks."""
        with self._lock:
            self._block_callback = callback
            if callback is not None and replay_buffered:
                # Keep attachment and replay atomic with appending new audio.
                for block in self._audio_data:
                    if not self._deliver_block(block, callback):
                        break

    def set_block_callback_error_handler(
        self,
        handler: Callable[[Exception], None] | None,
    ) -> None:
        """Register a handler for the first per-block callback failure."""
        with self._lock:
            self._on_block_callback_error = handler

    def set_recording_limit_callback(
        self,
        callback: Callable[[float], None] | None,
    ) -> None:
        """Register a callback fired when max recording duration is reached."""
        with self._lock:
            self._on_recording_limit = callback

    def set_capture_error_callback(
        self, callback: Callable[[str], None] | None
    ) -> None:
        """Report an input stream that stops unexpectedly."""
        with self._lock:
            self._on_capture_error = callback

    def set_capture_start_callback(self, callback: Callable[[], None] | None) -> None:
        """Run ``callback`` just before a recording opens the microphone."""
        self._on_capture_start = callback

    def run_while_idle(self, action: Callable[[], _T]) -> _T | None:
        """Release the idle microphone and run ``action``, unless recording.

        Holding the lifecycle lock means a recording cannot start until
        ``action`` returns, so ``action`` may open its own input stream.
        """
        with self._lifecycle_lock:
            if self._closed or self.is_recording():
                return None
            self._release_stream()
            return action()

    def start_recording(self) -> None:
        """Start recording audio."""
        with self._lifecycle_lock:
            callback = self._on_capture_start
            if callback is not None:
                try:
                    callback()
                except Exception as exc:
                    # Capture matters more than whatever the hook was stopping.
                    diagnostics.warning(
                        "Could not prepare the microphone for recording.",
                        exception=exc,
                    )
            self._start_recording()

    def _start_recording(self, *, preparing: bool = False) -> None:
        if self._closed:
            raise RuntimeError("Audio recorder is closed")
        with self._lock:
            if self._recording:
                return
        backend = sd
        if backend is None:
            raise RuntimeError(
                "sounddevice/PortAudio is unavailable; install PortAudio before recording"
            )

        reusable = self._reuse_ready_stream()
        with self._lock:
            if self._recording:
                return

            self._activation_time = None
            self._recovery_started = None
            if reusable and not preparing and self._stream is not None:
                with contextlib.suppress(Exception):
                    self._activation_time = float(self._stream.time)
            self._recording = not preparing
            self._audio_data = []
            self._recording_start = time.time()
            self._last_progress = time.monotonic()
            self._trimmed_blocks = 0
            self._block_callback_failed = False
            self._recording_limit_reached = False
            self._capture_error_reported = False
            self._input_overflowed = False

        if reusable:
            diagnostics.debug("Reusing ready microphone stream.")
            return
        self._first_callback.clear()

        input_status.clear_active()

        # Buffer callbacks during start. A failed preferred stream must not
        # feed its early blocks to either the full recording or live VAD.
        stream = None
        try:
            callback_state: _CallbackState

            def make_stream(**kwargs: object) -> InputStream:
                nonlocal callback_state
                self._first_callback.clear()
                state = _CallbackState()
                callback_state = state

                def candidate_callback(
                    indata: np.ndarray,
                    frames: int,
                    time_info: _CallbackTime | None,
                    status: CallbackFlags | None,
                ) -> None:
                    self._last_callback = time.monotonic()
                    self._first_callback.set()
                    with state.lock:
                        if not state.ready:
                            if not preparing:
                                state.buffered.append(
                                    (indata.copy(), frames, time_info, status)
                                )
                        else:
                            self._audio_callback(indata, frames, time_info, status)

                kwargs["callback"] = candidate_callback
                return backend.InputStream(**kwargs)

            with input_backend.lock:
                input_backend.refresh_if_pending()
                stream, selection = open_input_stream(
                    self.config.get("microphone", None),
                    make_stream,
                    backend=backend,
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype=np.float32,
                    callback=self._audio_callback,
                    blocksize=int(self.sample_rate * 0.1),  # 100ms blocks
                )
                input_backend.stream_opened()
                self._stream = stream
                self._last_progress = time.monotonic()
                if not self._first_callback.is_set():
                    self._last_callback = self._last_progress
                if selection.reason in ("preferred", "system_default"):
                    diagnostics.debug("Opened selected microphone stream.")
                else:
                    diagnostics.debug("Opened fallback microphone stream.")
                self._selection = selection
                input_status.set_active(selection)
                with callback_state.lock:
                    for block, frames, time_info, status in callback_state.buffered:
                        self._audio_callback(block, frames, time_info, status)
                    callback_state.buffered.clear()
                    callback_state.ready = True
            threading.Thread(
                target=self._watch_stream, args=(stream,), daemon=True
            ).start()
        except Exception as exc:
            self._rollback_failed_start(stream)
            input_status.set_error(f"Could not open a microphone: {exc}")
            raise

    def _recover_idle_stream(
        self, stream: InputStream, *, active: bool, input_added: bool = False
    ) -> bool:
        """Retire a failed idle stream unless the hotkey won the race."""
        with self._lifecycle_lock, input_backend.lock:
            if self._closed or self._stream is not stream:
                return True
            with self._lock:
                # The duration limit can stop capture before finalization takes the buffer.
                if self._recording or self._audio_data:
                    return False
            gap = time.monotonic() - self._last_callback
            manual = input_backend.refresh_pending
            if active and not manual and not input_added and gap < _STALL_SECONDS:
                return False
            # One startup block followed by another stall is not a healthy retry.
            short_lived = (
                self._recovery_started is not None
                and self._last_callback - self._recovery_started < _STALL_SECONDS
            )
            received_audio = self._first_callback.is_set()
            try:
                if not manual:
                    if input_added:
                        diagnostics.debug("Input added. Retrying preferred microphone.")
                    else:
                        diagnostics.warning(
                            "Idle microphone callbacks stalled. Refreshing input.",
                            elapsed_s=gap,
                        )
                    input_backend.mark_stale()
                self._release_stream()
                if manual or self._closed or not self._keep_ready():
                    return True
                if not input_added and (not received_audio or short_lived):
                    self._report_readiness_failure()
                    return True
                # Let the new watcher check for callbacks. Waiting here would
                # block the hotkey for the entire readiness timeout.
                self._start_recording(preparing=True)
                self._recovery_started = time.monotonic()
            except Exception as exc:
                diagnostics.debug(
                    "Background microphone recovery failed.", exception=exc
                )
                self._report_readiness_failure()
            return True

    def _preferred_missing(self) -> bool:
        return (
            self._selection is not None
            and self._selection.reason == "preferred_missing"
        )

    def _watch_stream(self, stream: InputStream) -> None:
        """Recover idle input or finalize a recording when capture stops."""
        while True:
            time.sleep(0.3)
            # PortAudio status queries must not overlap close or reinitialize.
            with input_backend.lock:
                with self._lock:
                    if self._stream is not stream:
                        return
                    recording = self._recording
                try:
                    active = stream.active
                except Exception as exc:
                    diagnostics.debug(
                        "Could not check microphone activity.", exception=exc
                    )
                    active = False
                refresh_idle = input_backend.refresh_pending
                missing = self._preferred_missing()
            if not recording:
                # Probe outside the locks. The hotkey must not wait on Windows
                # enumeration, and the device resolver still decides what opens.
                input_added = (
                    missing and self._keep_ready() and input_backend.input_added()
                )
                if (
                    not active
                    or refresh_idle
                    or input_added
                    or time.monotonic() - self._last_callback >= _STALL_SECONDS
                ) and self._recover_idle_stream(
                    stream, active=active, input_added=input_added
                ):
                    return
                continue
            if (
                active
                and recording
                and self._report_capture_error(
                    "Microphone stopped delivering audio",
                    stream=stream,
                    only_if_stalled=True,
                )
            ):
                return
            if not active:
                self._report_capture_error(
                    "Microphone disconnected or stopped", stream=stream
                )
                return

    def _report_capture_error(
        self,
        message: str,
        *,
        stream: InputStream | None = None,
        only_if_stalled: bool = False,
    ) -> bool:
        with input_backend.lock:
            with self._lock:
                if (
                    self._capture_error_reported
                    or not self._recording
                    or (stream is not None and self._stream is not stream)
                ):
                    return False
                if only_if_stalled:
                    gap = time.monotonic() - self._last_progress
                    if gap < _STALL_SECONDS:
                        return False
                    diagnostics.warning(
                        "Microphone capture stalled. Fully trimmed blocks:",
                        count=self._trimmed_blocks,
                        elapsed_s=gap,
                    )
                self._capture_error_reported = True
                callback = self._on_capture_error
            input_status.set_error(message)
            input_backend.mark_stale()
        if callback is not None:
            callback(message)
        return True

    def _rollback_failed_start(self, stream: InputStream | None) -> None:
        """Close a partly opened stream and clear recording state."""
        with self._lock:
            self._recording = False
            self._audio_data = []
            self._recording_start = None

        with input_backend.lock:
            tracked = self._stream is stream and stream is not None
            self._stream = None
            if stream is not None:
                # Preserve the original startup error if cleanup also fails.
                with contextlib.suppress(Exception):
                    stream.close()
            if tracked:
                with contextlib.suppress(Exception):
                    input_backend.stream_closed()

    def stop_recording(self) -> AudioData | None:
        with self._lifecycle_lock:
            return self._stop_recording()

    def _stop_recording(self) -> AudioData | None:
        """
        Stop recording and return the audio data.

        Returns:
            AudioData containing the recorded audio, or None if no data recorded
        """
        with self._lock:
            if not self._recording and not self._audio_data:
                return None
            empty = not self._audio_data
            trimmed = self._trimmed_blocks
            self._recording = False

        refresh_failed = False
        with input_backend.lock:
            if empty and not self._capture_error_reported:
                diagnostics.warning(
                    "Empty capture. Fully trimmed blocks:", count=trimmed
                )
                input_backend.mark_stale()
            keep = False
            if self._keep_ready() and not self._capture_error_reported:
                with contextlib.suppress(Exception):
                    keep = self._stream is not None and self._stream.active
                keep = keep and not input_backend.refresh_pending and not self._closed
            stream = None if keep else self._stream
            if not keep:
                self._stream = None
            if stream:
                with contextlib.suppress(Exception):
                    stream.stop()
                with contextlib.suppress(Exception):
                    stream.close()
                try:
                    input_backend.stream_closed()
                except Exception as exc:
                    refresh_failed = True
                    diagnostics.warning("Microphone refresh failed.", exception=exc)
                    input_status.set_error(f"Microphone refresh failed: {exc}")
        if not keep and not self._capture_error_reported and not refresh_failed:
            input_status.clear_active()

        with self._lock:
            if not self._audio_data:
                return None

            audio = np.concatenate(self._audio_data, axis=0).flatten()
            duration = len(audio) / self.sample_rate
            self._audio_data = []
            return AudioData(
                audio=audio,
                sample_rate=self.sample_rate,
                duration=duration,
                input_overflowed=self._input_overflowed,
            )

    def is_recording(self) -> bool:
        """Check if currently recording."""
        with self._lock:
            return self._recording

    def recent_blocks(self, count: int) -> list[np.ndarray]:
        """Return up to ``count`` of the active recording's newest blocks, unmodified."""
        with self._lock:
            return self._audio_data[-count:] if self._recording else []

    def _deliver_block(
        self, block: np.ndarray, callback: Callable[[np.ndarray], None]
    ) -> bool:
        """Disable a failed live callback while preserving the full recording."""
        try:
            callback(block)
            return True
        except Exception as exc:
            with self._lock:
                should_report = not self._block_callback_failed
                self._block_callback_failed = True
                self._block_callback = None
                error_handler = self._on_block_callback_error
            if should_report:
                diagnostics.warning(
                    "Audio block callback failed; disabling live callback.",
                    exception=exc,
                )
                if error_handler is not None:
                    error_handler(exc)
            return False

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: _CallbackTime | None,
        status: CallbackFlags | None,
    ) -> None:
        """Callback for audio stream."""
        audio_block: np.ndarray | None = None
        block_callback: Callable[[np.ndarray], None] | None = None
        recording_limit_callback: Callable[[float], None] | None = None
        recording_limit_duration: float | None = None
        with self._lock:
            if not self._recording:
                return

            activation = getattr(self, "_activation_time", None)
            if activation is not None:
                try:
                    adc_time = (
                        float(time_info.inputBufferAdcTime)
                        if time_info is not None
                        else 0.0
                    )
                    if np.isfinite(adc_time) and adc_time > 0:
                        trim = max(
                            0, int(np.ceil((activation - adc_time) * self.sample_rate))
                        )
                        indata = indata[min(trim, len(indata)) :]
                except (AttributeError, TypeError, ValueError):
                    pass
                if not len(indata):
                    self._trimmed_blocks += 1
                    return

            if status and status.input_overflow:
                self._input_overflowed = True

            samples_recorded = sum(block.shape[0] for block in self._audio_data)
            max_samples = getattr(self, "_max_recording_samples", None)
            available_samples = (
                indata.shape[0]
                if max_samples is None
                else max_samples - samples_recorded
            )

            if available_samples <= 0:
                self._recording = False
            else:
                samples_to_append = min(indata.shape[0], available_samples)
                audio_block = indata[:samples_to_append].copy()
                self._audio_data.append(audio_block)
                self._last_progress = time.monotonic()

                reached_limit = (
                    max_samples is not None
                    and samples_recorded + samples_to_append >= max_samples
                )
                if reached_limit:
                    self._recording = False

            if not self._recording and not getattr(
                self, "_recording_limit_reached", False
            ):
                self._recording_limit_reached = True
                recording_limit_callback = getattr(self, "_on_recording_limit", None)
                recording_limit_duration = self.max_recording_duration

            block_callback = self._block_callback

        if block_callback is not None and audio_block is not None:
            self._deliver_block(audio_block, block_callback)

        if (
            recording_limit_callback is not None
            and recording_limit_duration is not None
        ):
            recording_limit_callback(recording_limit_duration)

    def get_recording_duration(self) -> float:
        """Get current recording duration in seconds."""
        with self._lock:
            if self._recording_start and self._recording:
                return time.time() - self._recording_start
            if self._audio_data:
                return len(np.concatenate(self._audio_data)) / self.sample_rate
            return 0.0
