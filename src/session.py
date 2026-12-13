"""Per-attempt dictation lifecycle state."""

import enum
import threading
from typing import TYPE_CHECKING

from .hotkey import RecordingRequest

if TYPE_CHECKING:
    from .usage_stats import SessionCollector


class Stage(enum.Enum):
    """Where an accepted attempt is. Stages only move forward."""

    # Startup through recording. Any stop path may claim it.
    ACTIVE = "active"
    # One stop path owns finalization. Cancel still applies.
    STOPPING = "stopping"
    # Clipboard and logging output began. Cancel no longer applies.
    DELIVERING = "delivering"
    # Torn down. Every late callback for this attempt is stale.
    DONE = "done"


class Session:
    """One accepted dictation attempt, from startup through teardown.

    MurmurApp makes every stage change while holding its recording stop lock,
    so a claim and the UI feedback that goes with it stay one atomic step. A
    new attempt gets a new Session, so it cannot inherit stale flags.
    """

    def __init__(self, session_id: int, request: RecordingRequest) -> None:
        # Increases per attempt; the overlay uses it to drop late older requests.
        self.id = session_id
        self.request = request
        self.stage = Stage.ACTIVE
        self.stats: SessionCollector | None = None
        self.capture_error = False
        self.live_degraded_reason: str | None = None
        self.limit_stop_started = False
        # Set when the duration cap, not the user, stopped capture.
        self.limit_stop_seconds: float | None = None
        # Source app id of the media this attempt paused, if any.
        self.paused_media_source: str | None = None

    @property
    def cancelled(self) -> threading.Event:
        """Shared with live workers and transcription; set by stop or cancel."""
        return self.request.cancelled

    @property
    def cancellable(self) -> bool:
        """Whether cancel or Exit can still discard this attempt's output."""
        return self.stage in (Stage.ACTIVE, Stage.STOPPING)

    def claim_stop(self) -> bool:
        """Let exactly one stop path own finalization."""
        if self.stage is not Stage.ACTIVE:
            return False
        self.stage = Stage.STOPPING
        return True

    def claim_delivery(self) -> bool:
        """Let output begin once, and only before teardown."""
        if not self.cancellable:
            return False
        self.stage = Stage.DELIVERING
        return True

    def finish(self) -> None:
        """Mark teardown so late callbacks are rejected."""
        self.stage = Stage.DONE
