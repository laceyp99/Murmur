"""
Hotkey handling module for murmur.
Manages global hotkey registration and callbacks.
"""

import contextlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import keyboard

from . import diagnostics
from .config import DEFAULT_CONFIG, get_config


def is_hotkey_valid(hotkey: str) -> bool:
    """Return whether the keyboard library can parse the supplied hotkey."""
    if not isinstance(hotkey, str):
        return False

    normalized_hotkey = hotkey.strip()
    if not normalized_hotkey:
        return False

    try:
        keyboard.parse_hotkey_combinations(normalized_hotkey)
    except Exception:
        return False

    return True


class HotkeyState(Enum):
    """State of the hotkey system."""

    IDLE = "idle"
    RECORDING = "recording"
    PROCESSING = "processing"


@dataclass
class HotkeyEvent:
    """Event data for hotkey callbacks."""

    hotkey: str
    state: HotkeyState


class RecordingRequest:
    """One hotkey attempt whose cancel/commit boundary is atomic."""

    def __init__(self) -> None:
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._committed = False
        self._active = True

    def commit_capture(self) -> bool:
        """Commit capture unless an earlier stop or shutdown cancelled it."""
        with self._lock:
            if not self._active or self.cancelled.is_set():
                return False
            self._committed = True
            return True

    def request_stop(self) -> bool:
        """Record a stop and return whether capture had already committed."""
        with self._lock:
            committed = self._committed
            if not committed:
                self.cancelled.set()
            return committed

    def invalidate(self) -> None:
        """Make callbacks from a superseded attempt harmless."""
        with self._lock:
            self._active = False
            if not self._committed:
                self.cancelled.set()

    @property
    def capture_committed(self) -> bool:
        """Whether this attempt crossed the successful capture boundary."""
        with self._lock:
            return self._committed and self._active

    @property
    def is_active(self) -> bool:
        """False once a later press or `set_idle()` has superseded this request."""
        with self._lock:
            return self._active


class _ChordGuard:
    """Remember which activation-key presses a single-chord hotkey consumed.

    The key hook calls `allow` for every activation-key event, and the hotkey
    callback calls `claim` when the chord matches.
    """

    def __init__(self) -> None:
        self._held: set[int] = set()
        self._fresh: int | None = None
        self._consumed: set[int] = set()

    def allow(self, event: keyboard.KeyboardEvent) -> bool:
        """Return False for repeats and release of a consumed key."""
        consumed = event.scan_code in self._consumed
        if event.event_type == keyboard.KEY_UP:
            self._held.discard(event.scan_code)
            self._fresh = None
            self._consumed.discard(event.scan_code)
        else:
            self._fresh = None if event.scan_code in self._held else event.scan_code
            self._held.add(event.scan_code)  # ty: ignore[invalid-argument-type]
        # Keep suppressing after modifiers are released, when add_hotkey no
        # longer matches the chord and would leak key-up to a focused player.
        return not consumed

    def claim(self) -> bool:
        """Consume the fresh press that completed the chord, if there is one."""
        # A key held before the chord matched already reached the app.
        # Let its repeats and release through instead of consuming it.
        if self._fresh is None:
            return False
        self._consumed.add(self._fresh)
        self._fresh = None
        return True


@dataclass
class _Binding:
    hotkey: str
    keys: set[int]
    guard: _ChordGuard | None
    remove: Callable[[], None] | None = None

    def matches(self, hotkey: str) -> bool:
        return self.hotkey.casefold() == hotkey.casefold()


def _remove_hook(remove: Callable[[], None]) -> None:
    try:
        remove()
    except Exception as exc:
        diagnostics.warning("Failed to remove hotkey hook.", exception=exc)


class HotkeyManager:
    """
    Manages global hotkey registration and state.

    Provides a toggle-based interface where pressing the hotkey
    starts recording, and pressing it again stops recording.
    """

    def __init__(self) -> None:
        self.config = get_config()
        self._state: HotkeyState = HotkeyState.IDLE
        self._on_start: Callable[[RecordingRequest], None] | None = None
        self._on_stop: Callable[[RecordingRequest, bool], None] | None = None
        self._on_state_change: Callable[[HotkeyState], None] | None = None
        self._binding: _Binding | None = None
        self._key_hooks: dict[int, Callable[[], None]] = {}
        self._binding_lock = threading.Lock()
        self._changing = False
        self._lock = threading.Lock()
        self._request: RecordingRequest | None = None
        self._stopped = False

    def register(
        self,
        on_start: Callable[[RecordingRequest], None] | None = None,
        on_stop: Callable[[RecordingRequest, bool], None] | None = None,
        on_state_change: Callable[[HotkeyState], None] | None = None,
    ) -> bool:
        """
        Register the global hotkey.

        Args:
            on_start: Callback when recording should start.
            on_stop: Callback when recording should stop.
            on_state_change: Callback when state changes.

        Returns:
            True if registration successful, False otherwise.
        """
        with self._binding_lock:
            with self._lock:
                self._changing = True
                self._on_start = on_start
                self._on_stop = on_stop
                self._on_state_change = on_state_change
            try:
                self._activate(self._candidate(self.config.hotkey.strip()))
                return self.is_registered()
            finally:
                self._changing = False

    @property
    def active_hotkey(self) -> str | None:
        """Shortcut currently listening, independent of the saved preference."""
        binding = self._binding
        return binding.hotkey if binding else None

    def apply_hotkey(
        self, preferred: str, save: Callable[[bool], bool]
    ) -> Literal["saved", "failed", "busy", "unsaved"]:
        """Save other settings even when we cannot apply the requested shortcut."""
        preferred = preferred.strip()
        with self._binding_lock:
            if (
                self._binding
                and self._binding.matches(preferred)
                and preferred == self.config.hotkey
            ):
                return "saved" if save(True) else "unsaved"

            with self._lock:
                busy = self._stopped or self._state != HotkeyState.IDLE
                self._changing = not busy
            if busy:
                return "busy" if save(False) else "unsaved"

            try:
                candidate = self._candidate(preferred)
                if candidate is None or not candidate.matches(preferred):
                    self._activate(candidate)
                    return "failed" if save(False) else "unsaved"
                try:
                    if not save(True):
                        return "unsaved"
                    self._activate(candidate)
                    return "saved"
                finally:
                    if candidate is not self._binding:
                        self._discard(candidate)
            finally:
                self._changing = False

    def _candidate(self, preferred: str) -> _Binding | None:
        if self._binding and self._binding.matches(preferred):
            return self._binding
        binding = self._install(preferred)
        if binding is not None or self._binding is not None:
            return binding or self._binding
        default = str(DEFAULT_CONFIG["hotkey"])
        return (
            self._install(default)
            if preferred.casefold() != default.casefold()
            else None
        )

    def _install(self, hotkey: str) -> _Binding | None:
        try:
            if not hotkey:
                raise ValueError("Empty hotkey")
            steps = keyboard.parse_hotkey_combinations(hotkey)
            # Sequences need their releases to advance the library's state.
            keys = (
                {
                    scan_code
                    for combination in steps[0]
                    for scan_code in combination
                    if not keyboard.is_modifier(scan_code)
                }
                if len(steps) == 1
                else set()
            )
            binding = _Binding(hotkey, keys, _ChordGuard() if keys else None)
            # keyboard tracks removers by scan code. Reuse shared hooks until
            # the old or proposed binding is retired, or removal can leak a hook.
            for code in sorted(keys - self._key_hooks.keys()):
                self._key_hooks[code] = keyboard.hook_key(
                    code, lambda event: self._allow_key(event), suppress=True
                )
            binding.remove = keyboard.add_hotkey(
                hotkey, lambda: self._on_hotkey_pressed(binding), suppress=True
            )
            diagnostics.info("Hotkey registered successfully.")
            return binding
        except Exception as exc:
            self._prune_keys()
            diagnostics.warning("Failed to register hotkey.", exception=exc)
            return None

    def _allow_key(self, event: keyboard.KeyboardEvent) -> bool:
        binding = self._binding
        if binding and binding.guard and event.scan_code in binding.keys:
            return binding.guard.allow(event)
        return True

    def _prune_keys(self) -> None:
        keep = self._binding.keys if self._binding else set()
        for code in self._key_hooks.keys() - keep:
            _remove_hook(self._key_hooks.pop(code))

    def _discard(self, binding: _Binding) -> None:
        if binding.remove:
            _remove_hook(binding.remove)
        self._prune_keys()

    def _activate(self, binding: _Binding | None) -> None:
        with self._lock:
            previous = self._binding
            self._binding = binding
        if previous and previous is not binding:
            self._discard(previous)

    def unregister(self) -> None:
        """Unregister the global hotkey."""
        with self._binding_lock:
            self._activate(None)

    def _on_hotkey_pressed(self, binding: _Binding | None = None) -> bool:
        """Handle hotkey press event."""
        with self._lock:
            if self._stopped or self._changing or binding is not self._binding:
                return True
            guard = binding.guard if binding else None
            if guard is not None and not guard.claim():
                return True
            if self._state == HotkeyState.IDLE:
                if self._request is not None:
                    self._request.invalidate()
                request = RecordingRequest()
                self._request = request
                self._set_state(HotkeyState.RECORDING)
                if self._on_start:
                    # Run callback in separate thread to avoid blocking
                    threading.Thread(target=self._on_start, args=(request,)).start()

            elif self._state == HotkeyState.RECORDING:
                self._set_state(HotkeyState.PROCESSING)
                request = self._request
                if request is not None and self._on_stop:
                    committed = request.request_stop()
                    threading.Thread(
                        target=self._on_stop, args=(request, committed)
                    ).start()
            return False

    def _set_state(self, state: HotkeyState) -> None:
        """Set the current state and notify listeners."""
        self._state = state
        if self._on_state_change:
            self._on_state_change(state)

    def set_idle(self) -> None:
        """Set state back to idle (called after processing complete)."""
        with self._lock:
            if self._request is not None:
                self._request.invalidate()
                self._request = None
            self._set_state(HotkeyState.IDLE)

    def stop_requests(self) -> RecordingRequest | None:
        """Reject future activations and cancel any preparation in progress."""
        with self._lock:
            self._stopped = True
            request = self._request
            if request is not None:
                request.request_stop()
            return request

    def stop_requests_if_idle(self) -> bool:
        """Reject future activations only when no session is recording or processing.

        Used before restarting to update, so the idle check and the hotkey block
        happen atomically and no dictation can start in between.
        """
        with self._lock:
            if self._stopped or self._state != HotkeyState.IDLE:
                return False
            self._stopped = True
            return True

    def resume_requests(self) -> None:
        """Accept activations again after an abandoned stop_requests_if_idle()."""
        with self._lock:
            self._stopped = False

    def set_processing(self) -> None:
        """Set state to processing."""
        with self._lock:
            self._set_state(HotkeyState.PROCESSING)

    def get_state(self) -> HotkeyState:
        """Get the current state."""
        return self._state

    def is_registered(self) -> bool:
        """Check if the hotkey is registered."""
        return self._binding is not None


def wait_for_exit() -> None:
    """
    Block until the user presses Escape or Ctrl+C.

    This is useful for keeping the main thread alive while
    hotkeys are being processed in the background.
    """
    diagnostics.info("murmur is running. Press Escape or Ctrl+C to exit.")
    with contextlib.suppress(KeyboardInterrupt):
        keyboard.wait("escape")
