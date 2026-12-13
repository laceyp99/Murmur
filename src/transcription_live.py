from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import TYPE_CHECKING, Protocol

from . import diagnostics
from .observations import ObservationCallback, observe_transcription

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np


class LiveSegmentLike(Protocol):
    """Structural type for live segments accepted by the worker."""

    @property
    def segment_id(self) -> int: ...

    @property
    def audio(self) -> np.ndarray: ...

    @property
    def sample_rate(self) -> int: ...

    @property
    def duration(self) -> float: ...


class LiveTranscriberLike(Protocol):
    """Structural type for transcribers used by the live worker."""

    def transcribe_segment(self, segment: LiveSegmentLike) -> str: ...


@dataclass(frozen=True)
class TranscriptChunk:
    """One completed live transcription chunk."""

    segment_id: int
    text: str
    latency_seconds: float


@dataclass(frozen=True)
class LiveSegmentMetrics:
    """Summary metrics for live chunks that contributed transcript text."""

    segment_count: int
    latency_avg_seconds: float | None
    latency_max_seconds: float | None

    @classmethod
    def empty(cls) -> LiveSegmentMetrics:
        """Return the default summary when no live chunks contributed text."""
        return cls(
            segment_count=0,
            latency_avg_seconds=None,
            latency_max_seconds=None,
        )


class TranscriptAccumulator:
    """Store completed transcript chunks and expose them in segment order."""

    def __init__(self) -> None:
        self._chunks: dict[int, TranscriptChunk] = {}
        self._lock = threading.RLock()

    def add_chunk(self, chunk: TranscriptChunk) -> bool:
        """Store a chunk and report whether it added new transcript text."""
        if not chunk.text:
            return False

        with self._lock:
            self._chunks[chunk.segment_id] = chunk
            return True

    def ordered_chunks(self) -> list[TranscriptChunk]:
        """Return chunks in ascending segment order."""
        with self._lock:
            return [self._chunks[key] for key in sorted(self._chunks)]

    def get_text(self) -> str:
        """Return the concatenated live transcript in segment order."""
        return " ".join(chunk.text for chunk in self.ordered_chunks())

    def get_metrics(self) -> LiveSegmentMetrics:
        """Return latency metrics for chunks that contributed transcript text."""
        chunks = self.ordered_chunks()
        if not chunks:
            return LiveSegmentMetrics.empty()

        latencies = [chunk.latency_seconds for chunk in chunks]
        return LiveSegmentMetrics(
            segment_count=len(latencies),
            latency_avg_seconds=sum(latencies) / len(latencies),
            latency_max_seconds=max(latencies),
        )


class LiveTranscriptionWorker:
    """Serially transcribe sealed live segments in a background worker."""

    def __init__(
        self,
        transcriber: LiveTranscriberLike,
        accumulator: TranscriptAccumulator,
        on_segment_queued: Callable[[LiveSegmentLike], None] | None = None,
        on_segment_failed: Callable[[LiveSegmentLike, Exception, int], None]
        | None = None,
        on_segment_transcribed: Callable[[TranscriptChunk], None] | None = None,
        on_chunk_appended: Callable[[TranscriptChunk, str], None] | None = None,
        on_worker_degraded: Callable[[str], None] | None = None,
        queue_timeout_seconds: float = 0.1,
        max_segment_retries: int = 1,
        observer: ObservationCallback | None = None,
    ) -> None:
        self.transcriber = transcriber
        self.accumulator = accumulator
        self.on_segment_queued = on_segment_queued
        self.on_segment_failed = on_segment_failed
        self.on_segment_transcribed = on_segment_transcribed
        self.on_chunk_appended = on_chunk_appended
        self.on_worker_degraded = on_worker_degraded
        self.queue_timeout_seconds = queue_timeout_seconds
        self.max_segment_retries = max_segment_retries
        self.observer = observer
        self._queue: Queue[LiveSegmentLike | None] = Queue()
        self._thread: threading.Thread | None = None
        self._running = False
        self._state_lock = threading.RLock()
        self._cancelled = threading.Event()
        self.has_failures = False
        self.failure_count = 0
        self.last_error: str | None = None
        self._degraded_notified = False

    def start(self) -> None:
        """Start the background transcription worker."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._run,
            name="live-transcription",
            daemon=True,
        )
        self._thread.start()

    def submit_segment(self, segment: LiveSegmentLike) -> None:
        """Queue a sealed segment for serial transcription."""
        with self._state_lock:
            if not self._running or self._cancelled.is_set():
                return
            self._queue.put(segment)
        self._invoke_callback("on_segment_queued", segment)

    def cancel(self) -> None:
        """Discard queued work without waiting for an active model call."""
        with self._state_lock:
            self._cancelled.set()
            self._running = False
            while True:
                try:
                    self._queue.get_nowait()
                except Empty:
                    break
            self._queue.put(None)

    def stop(self) -> None:
        """Stop the background worker after finishing already queued segments.

        New segments submitted after shutdown begins are ignored, but any
        segments already queued before the shutdown sentinel may still be
        transcribed before the worker thread exits.
        """
        with self._state_lock:
            if self._running:
                self._running = False
                self._queue.put(None)
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _run(self) -> None:
        while True:
            try:
                segment = self._queue.get(timeout=self.queue_timeout_seconds)
            except Empty:
                if self._running:
                    continue
                break

            if segment is None or self._cancelled.is_set():
                break

            chunk = self._transcribe_segment_with_retry(segment)
            if chunk is None or self._cancelled.is_set():
                continue

            self._invoke_callback("on_segment_transcribed", chunk)

            if self.accumulator.add_chunk(chunk):
                self._invoke_callback(
                    "on_chunk_appended", chunk, self.accumulator.get_text()
                )

    def _transcribe_segment_with_retry(
        self,
        segment: LiveSegmentLike,
    ) -> TranscriptChunk | None:
        last_error: Exception | None = None

        for attempt_count in range(1, self.max_segment_retries + 2):
            if self._cancelled.is_set():
                return None
            start_time = time.time()
            try:
                with observe_transcription(self.observer, stage="whisper_live"):
                    text = self.transcriber.transcribe_segment(segment)
            except Exception as exc:
                if self._cancelled.is_set():
                    return None
                last_error = exc
                if attempt_count <= self.max_segment_retries:
                    continue

                diagnostics.warning(
                    "Live transcription failed for segment.",
                    segment_id=segment.segment_id,
                    attempts=attempt_count,
                    exception=exc,
                )
                message = (
                    "Live transcription failed for "
                    f"segment {segment.segment_id} after {attempt_count} attempts."
                )
                self._record_failure(message)
                self._invoke_callback("on_segment_failed", segment, exc, attempt_count)
                return None

            latency_seconds = time.time() - start_time
            return TranscriptChunk(
                segment_id=segment.segment_id,
                text=text,
                latency_seconds=latency_seconds,
            )

        if last_error is not None:
            self._record_failure(
                f"Live transcription failed for segment {segment.segment_id}."
            )
        return None

    def _record_failure(self, message: str) -> None:
        with self._state_lock:
            self.has_failures = True
            self.failure_count += 1
            self.last_error = message
            should_notify = not self._degraded_notified
            if should_notify:
                self._degraded_notified = True

        if should_notify:
            self._invoke_callback("on_worker_degraded", message)

    def _invoke_callback(self, attr_name: str, *args: object) -> None:
        callback = getattr(self, attr_name)
        if callback is None:
            return

        try:
            callback(*args)
        except Exception as exc:
            diagnostics.warning("Live transcription callback failed.", exception=exc)

    def is_degraded(self) -> bool:
        with self._state_lock:
            return self.has_failures

    def get_last_error(self) -> str | None:
        with self._state_lock:
            return self.last_error
