"""
Main application module for murmur.
Orchestrates audio recording, transcription, and clipboard operations.
"""

import contextlib
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Literal

from . import diagnostics, updater
from .audio import AudioData, AudioRecorder
from .autostart import set_autostart
from .build_info import capture_build_info_in_background
from .cancellation import TranscriptionCancelledError, check_cancelled
from .clipboard import copy_to_clipboard
from .config import DEFAULT_CONFIG, ConfigError, get_config
from .hotkey import HotkeyManager, HotkeyState, RecordingRequest, is_hotkey_valid
from .logger import get_logger
from .media_control import get_media_controller
from .observations import (
    ObservationCallback,
    TranscriptionObservation,
    observe_transcription,
)
from .recording_overlay import (
    CANCELLED,
    CANCELLED_DONE,
    ERROR,
    HIDDEN,
    NOTICE,
    PROCESSING,
    RECORDING,
    RECOVERY,
    SUCCESS,
)
from .session import Session, Stage
from .transcription import FinalTranscript, Transcriber
from .transcription_live import (
    LiveSegmentLike,
    LiveSegmentMetrics,
    LiveTranscriptionWorker,
    TranscriptAccumulator,
    TranscriptChunk,
)
from .tray import TrayManager
from .usage_stats import SessionCollector, get_usage_stats
from .vad import (
    LiveSpeechSegment,
    LiveVADSegmentationWorker,
    VADSettings,
    WebRTCVADSegmenter,
)
from .windows_identity import configure_windows_app_identity

# Fixed, content-safe overlay messages; transcript text never reaches the overlay.
OVERLAY_START_FAILED = "Couldn't start recording"
OVERLAY_NO_AUDIO = "No audio captured"
OVERLAY_NO_SPEECH = "No speech detected"
OVERLAY_TRANSCRIPTION_FAILED = "Transcription failed"
OVERLAY_CLIPBOARD_FAILED = "Couldn't copy"
COPY_RECOVERY_SECONDS = 15
COPY_WARNING_SECONDS = 5
OVERLAY_AUDIO_INCOMPLETE = "Copied; some audio lost"
OVERLAY_COPIED_MIC_LOST = "Copied; mic disconnected"
OVERLAY_COPIED_NO_CLEANUP = "Copied without cleanup"


def _limit_copied_message(duration_seconds: float) -> str:
    """Name the recording limit that cut the dictation short."""
    if duration_seconds % 60 == 0:
        return f"Copied; stopped at {duration_seconds / 60:g} min limit"
    return f"Copied; stopped at {duration_seconds:g}s limit"


def _copied_message(
    session: Session, audio_data: AudioData, transcript: FinalTranscript
) -> str:
    """Name the most important caveat on copied text, or '' for a clean copy."""
    if session.capture_error:
        return OVERLAY_COPIED_MIC_LOST
    if session.limit_stop_seconds is not None:
        return _limit_copied_message(session.limit_stop_seconds)
    if audio_data.input_overflowed:
        return OVERLAY_AUDIO_INCOMPLETE
    if transcript.cleanup_status in {"failed", "unavailable"}:
        return OVERLAY_COPIED_NO_CLEANUP
    return ""


@dataclass
class _PendingCopy:
    session_id: int
    text: str = field(repr=False)
    success_message: str
    cleared: threading.Event = field(default_factory=threading.Event)
    retrying: bool = False
    expiring: bool = False


class MurmurApp:
    """
    Main application class that coordinates all components.

    Handles the workflow:
    1. Listen for hotkey
    2. Record audio
    3. Transcribe with Whisper
    4. Copy to clipboard
    5. Notify user
    """

    # The latest accepted attempt. It stays set, at Stage.DONE, once torn down.
    _session: Session | None = None
    # Last id handed out; the overlay compares ids to drop late older requests.
    _last_session_id = 0
    _pending_copy: _PendingCopy | None = None

    def __init__(self, preload_model: bool = True) -> None:
        """
        Initialize the murmur application.

        Args:
            preload_model: Whether to preload the Whisper model on startup.
        """
        configure_windows_app_identity()
        self.config = get_config()
        diagnostics.configure(
            enabled=self.config.diagnostic_logging,
            debug=self.config.diagnostic_debug,
        )
        diagnostics.debug("Initializing dictation services.")
        self.recorder = AudioRecorder()
        self.transcriber = Transcriber()
        self.segmenter: WebRTCVADSegmenter | None = None
        self.live_segmenter: LiveVADSegmentationWorker | None = None
        self.live_transcription_worker: LiveTranscriptionWorker | None = None
        self.live_transcript_accumulator: TranscriptAccumulator | None = None
        self.hotkey_manager = HotkeyManager()
        self.logger = get_logger()
        try:
            self._usage_stats = get_usage_stats()
        except Exception:
            self._usage_stats = None
            diagnostics.warning("Usage statistics are unavailable.")
        self.tray = TrayManager(
            on_exit_callback=self.stop,
            get_pending_copy=self._get_pending_copy,
            on_retry_copy=self._on_recovery,
            on_cancel_callback=self._on_recording_cancel,
            get_cancel_session_callback=self._get_cancel_session,
            on_update_callback=self._restart_to_update,
            can_update_callback=self._can_restart_to_update,
        )
        updater.set_ready_listener(lambda: self.tray.refresh_menu())
        self.media_controller = get_media_controller()
        self._media_pause_thread: threading.Thread | None = None
        self._media_resume_thread: threading.Thread | None = None
        self._ollama_warmup_thread: threading.Thread | None = None

        self._running = False
        self._vad_disabled = False
        self._live_vad_disabled = False
        # Guards session stage changes and the UI feedback that goes with them.
        self._recording_stop_lock = threading.RLock()
        # Serializes startup and finalization so attempts never overlap.
        self._lifecycle_lock = threading.RLock()
        self._shutdown_event = threading.Event()

        from .settings_gui import (
            set_overlay_audio_source,
            set_overlay_cancel_callback,
            set_overlay_recovery_callback,
            set_settings_failure_callback,
        )

        set_overlay_cancel_callback(self._on_recording_cancel)
        set_overlay_recovery_callback(self._on_recovery)
        set_overlay_audio_source(lambda count: self.recorder.recent_blocks(count))
        # The overlay shares the failed UI thread, so the tray reports this.
        set_settings_failure_callback(
            lambda: self.tray.set_status("Settings unavailable")
        )

        if preload_model:
            diagnostics.info("Preloading Whisper model...")
            self.transcriber.load_model()

        # Autostart is optional; reconcile disabled choices as well as enabled ones.
        try:
            set_autostart(self.config.start_with_windows)
        except OSError as exc:
            diagnostics.warning("Could not sync Start with Windows.", exception=exc)

    @property
    def _cancel_event(self) -> threading.Event:
        """The latest session's cancel flag, or a never-set flag before any."""
        session = self._session
        return session.cancelled if session is not None else threading.Event()

    def _stats_collector(self) -> SessionCollector | None:
        session = self._session
        return session.stats if session is not None else None

    def _stats(
        self,
        method: Literal["update", "stage", "issue", "issue_once", "finish"],
        *args: object,
        **kwargs: object,
    ) -> None:
        """Keep optional metadata collection outside dictation's failure path."""
        collector = self._stats_collector()
        if collector is not None:
            try:
                getattr(collector, method)(*args, **kwargs)
            except Exception:
                diagnostics.warning("Could not record usage statistics.")

    def _stats_observer(self) -> ObservationCallback | None:
        """Capture this collector so late observations cannot target a new session."""
        collector = self._stats_collector()
        if collector is None:
            return None

        def observe(event: TranscriptionObservation) -> None:
            stage = {
                "whisper_live": "live_whisper",
                "whisper_offline": "offline_whisper",
                "llm_cleanup": "ollama_cleanup",
            }.get(event["stage"], event["stage"])
            try:
                metadata = dict(event["metadata"])
                if "device" in metadata:
                    metadata["whisper_device"] = metadata.pop("device")
                collector.update(**metadata)
                outcome = (
                    "failed" if event["outcome"] == "unavailable" else event["outcome"]
                )
                collector.stage(
                    stage,
                    outcome,
                    event["seconds"],
                )
                # A disabled feature is not an issue; the stage outcome says "off".
                if outcome not in {"success", "cancelled", "off"}:
                    category = "skip" if outcome == "skipped" else event["category"]
                    collector.issue(
                        stage,
                        event["code"],
                        category=category
                        if category in {"error", "unavailable", "routing", "skip"}
                        else "error",
                        recovered=stage == "ollama_cleanup" and outcome == "failed",
                    )
            except Exception:
                diagnostics.warning("Could not record stage statistics.")

        return observe

    def start(self) -> None:
        """Start the application and begin listening for hotkeys."""
        if self._running or self._shutdown_event.is_set():
            return

        self._running = True
        should_retry_registration = False

        # Optional warmup finishes before hotkeys can begin a session. Failure
        # leaves ordinary on-demand recording available.
        try:
            self.recorder.prepare()
        except Exception:
            diagnostics.warning(
                "Could not keep microphone ready; using on-demand capture"
            )

        # Register hotkey
        configured_hotkey = self.config.hotkey
        success = self.hotkey_manager.register(
            on_start=self._on_recording_start,
            on_stop=self._on_recording_stop,
            on_state_change=self._on_state_change,
        )

        if not success:
            should_retry_registration = self._recover_failed_hotkey_registration()
            if should_retry_registration:
                success = self.hotkey_manager.register(
                    on_start=self._on_recording_start,
                    on_stop=self._on_recording_stop,
                    on_state_change=self._on_state_change,
                )

        if not success:
            self._running = False
            diagnostics.error("Failed to register hotkey. Exiting.")
            sys.exit(1)

        if self.config.get_startup_notice():
            diagnostics.warning("Configuration repaired. See Settings for details.")

        diagnostics.info("==================================================")
        diagnostics.info("murmur - Local Speech-to-Text")
        diagnostics.info("Hotkey registered. See Settings for the shortcut and model.")
        device = self.transcriber.get_device_info()["device"]
        if device in ("cpu", "cuda"):
            diagnostics.info("Transcription device", device=device)
        diagnostics.info("Training data logging", enabled=self.logger.is_enabled())
        if self.logger.is_enabled():
            diagnostics.info(
                "Privacy notice: raw WAV audio and transcription text will be stored locally until you delete them from Settings."
            )
            diagnostics.info(
                "Logged entries",
                count=self.logger.get_entry_count(),
                duration_s=self.logger.get_total_duration(),
            )
        diagnostics.info("==================================================")

        if success and should_retry_registration:
            # The saved hotkey changed under the user; say so in Settings too.
            self.config.add_setting_repair(
                "hotkey",
                saved=configured_hotkey,
                now=self.config.hotkey,
                reason="was invalid"
                if not is_hotkey_valid(configured_hotkey)
                else "couldn't be registered",
            )
            self._show_overlay(NOTICE, f"Hotkey reset to {self.config.hotkey}")
        else:
            # Start the shared UI thread now so the first recording shows promptly.
            self._show_overlay(HIDDEN)
        if self._start_ollama_warmup():
            diagnostics.info("Warming Ollama model in the background...")

    def _start_ollama_warmup(self) -> bool:
        """Load optional Ollama cleanup in the background so Stop does not wait.

        Runs at startup and at each recording start, because Ollama unloads an
        idle model and a cold reload otherwise lands after Stop.
        """
        if not (self.config.ollama_enabled and self.config.ollama_preload_model):
            return False
        running = self._ollama_warmup_thread
        if running is not None and running.is_alive():
            return False
        # Daemon so a slow endpoint never holds up exit; warmup has no state to save.
        thread = threading.Thread(
            target=self.transcriber.warm_llm_post_processor,
            name="murmur-ollama-warmup",
            daemon=True,
        )
        self._ollama_warmup_thread = thread
        thread.start()
        return True

    def _recover_failed_hotkey_registration(self) -> bool:
        """Reset a custom hotkey and report whether registration can be retried."""
        fallback_hotkey = DEFAULT_CONFIG["hotkey"]
        if self.config.hotkey == fallback_hotkey:
            diagnostics.warning(
                "Default hotkey could not be registered. "
                "Check permissions or whether another application is using it."
            )
            return False
        try:
            self.config.set("hotkey", fallback_hotkey)
        except ConfigError as exc:
            diagnostics.error("Failed to reset configured hotkey.", exception=exc)
            return False
        diagnostics.warning("Hotkey reset to default. See Settings for details.")
        return True

    def stop(self) -> None:
        """Stop the application."""
        if self._shutdown_event.is_set():
            return
        self._shutdown_event.set()
        self._close_overlay()
        self.hotkey_manager.stop_requests()
        with self._recording_stop_lock:
            self._clear_pending_copy()
            session = self._session
            if session is not None and session.cancellable:
                session.cancelled.set()
                self._cancel_live_workers()
                should_stop = session.claim_stop()
            else:
                should_stop = False
        self._running = False
        with contextlib.suppress(Exception):
            self.hotkey_manager.unregister()
        with contextlib.suppress(Exception):
            self.tray.stop()
        # Release even an idle persistent stream before model work can delay
        # shutdown. close() also prevents an in-flight warmup from reopening it.
        try:
            self.recorder.close()
        except Exception:
            diagnostics.warning("Failed to close microphone during shutdown")
        if should_stop:
            self._finish_recording_stop()
        else:
            # Barrier: wait for in-flight startup or finalization before exiting.
            with self._lifecycle_lock:
                try:
                    if self.recorder.is_recording():
                        self.recorder.stop_recording()
                except Exception:
                    diagnostics.warning("Failed to stop recording during shutdown")
                self._resume_owned_media()

        diagnostics.info("\nmurmur stopped.")
        service = getattr(self, "_usage_stats", None)
        if service is not None:
            with contextlib.suppress(Exception):
                service.close()

    def _on_recording_start(self, request: RecordingRequest) -> None:
        """Handle recording start."""
        with self._lifecycle_lock:
            self._start_recording_session(request)

    def _startup_abandoned(self, request: RecordingRequest) -> bool:
        """Whether Exit or a stop cancelled this attempt before capture committed."""
        # Superseding an uncommitted request also cancels it, so no is_active check.
        return self._shutdown_event.is_set() or request.cancelled.is_set()

    def _start_recording_session(self, request: RecordingRequest) -> None:
        """Serialize startup with teardown so a cancelled start cannot leak capture."""
        with self._recording_stop_lock:
            if self._startup_abandoned(request):
                return
            if self._get_pending_copy() == self._last_session_id:
                # The tray keeps the retry available while the next pill takes over.
                self._show_overlay(HIDDEN)
            self._last_session_id += 1
            session = Session(self._last_session_id, request)
            self._session = session
        service = getattr(self, "_usage_stats", None)
        if service is not None:
            try:
                session.stats = service.start_session()
            except Exception:
                diagnostics.warning("Could not begin usage statistics.")
        preparation_started = time.perf_counter()
        self.recorder.set_capture_error_callback(
            lambda message: self._on_capture_error(message, session=session)
        )
        self.recorder.set_recording_limit_callback(
            lambda duration: self._on_recording_limit_reached(duration, session=session)
        )
        self.tray.set_status("Preparing...")

        try:
            if self._startup_abandoned(request):
                self._abort_startup(session)
                return
            # Capture first. Optional preparation must not delay the microphone.
            self.recorder.start_recording()
            self._stats(
                "stage",
                "preparation",
                "success",
                time.perf_counter() - preparation_started,
            )
            # The atomic commit is the boundary; a stop that won it gets no capture.
            if self._shutdown_event.is_set() or not request.commit_capture():
                with contextlib.suppress(Exception):
                    self.recorder.stop_recording()
                self._abort_startup(session)
                return
        except Exception as e:
            self._stats("issue", "preparation", "capture_start_failed")
            self._stats(
                "finish", "cancelled" if self._startup_abandoned(request) else "failed"
            )
            self._resume_owned_media()
            self._stop_live_transcription()
            self._stop_live_segmentation()
            if not self._startup_abandoned(request):
                diagnostics.error("Could not start recording.", exception=e)
                self.tray.set_status("Error")
                self._show_overlay(ERROR, OVERLAY_START_FAILED)
            with self._recording_stop_lock:
                # A cancel that claimed this session releases the hotkey itself.
                if not session.cancelled.is_set():
                    session.finish()
                    self.hotkey_manager.set_idle()
            return

        # Show capture before worker setup or media calls. A concurrent cancel
        # must not be replaced by a late recording cue.
        with self._recording_stop_lock:
            if self._startup_abandoned(request) or session.stage is not Stage.ACTIVE:
                return
            diagnostics.info("Recording started...")
            self.tray.set_status("Recording...")
            self._show_overlay(RECORDING)

        try:
            self._start_live_transcription()
            self._start_live_segmentation()
        except Exception:
            # The full recording is already safe. Worker setup is optional.
            self._on_live_pipeline_degraded("Live worker startup failed")
            self._cancel_live_workers()
            self.recorder.set_block_callback(None)
            self.recorder.set_block_callback_error_handler(None)

        # The model loads while the user speaks instead of after Stop.
        self._start_ollama_warmup()

        if self.config.pause_media_while_recording and self._media_pause_allowed(
            session
        ):
            thread = threading.Thread(
                target=self._pause_media_for_session, args=(session,), daemon=True
            )
            # Track before starting so teardown always joins a running pause.
            self._media_pause_thread = thread
            try:
                thread.start()
            except RuntimeError:
                self._media_pause_thread = None
                diagnostics.warning("Could not start media pause worker")

    def _media_pause_allowed(self, session: Session) -> bool:
        """Do not start a media pause after this recording has begun stopping."""
        with self._recording_stop_lock:
            return (
                self._session is session
                and session.stage is Stage.ACTIVE
                and not self._startup_abandoned(session.request)
            )

    def _pause_media_for_session(self, session: Session) -> None:
        """Pause in the background; teardown joins before restoring playback."""
        try:
            if not self._media_pause_allowed(session):
                return
            playing = self.media_controller.is_media_playing()
            if playing and self._media_pause_allowed(session):
                session.paused_media_source = self.media_controller.pause()
                if session.paused_media_source is None:
                    diagnostics.warning("Failed to pause media playback")
        except Exception:
            diagnostics.warning("Failed to pause media playback")

    def _abort_startup(self, session: Session) -> None:
        """Undo a cancelled startup; the cancel owner releases the hotkey."""
        self._cancel_live_workers()
        self._resume_owned_media()
        self._stop_live_transcription()
        self._stop_live_segmentation()
        with self._recording_stop_lock:
            session.finish()
        self._stats("finish", "cancelled")

    def _resume_owned_media(self) -> None:
        """Resume the paused media session once, never whichever app is current."""
        thread = self._media_pause_thread
        self._media_pause_thread = None
        if thread is not None:
            # Capture is closed before joining. Wait for a late successful pause
            # so it cannot affect the next session or leave playback paused.
            thread.join()
        session = self._session
        source_id = session.paused_media_source if session is not None else None
        if session is None or source_id is None:
            return
        session.paused_media_source = None
        try:
            if not self.media_controller.play(source_id):
                diagnostics.warning("Failed to resume media playback")
        except Exception:
            diagnostics.warning("Failed to resume media playback")

    def _start_media_resume(self) -> None:
        """Restore playback beside finalization so a slow media call cannot delay
        the clipboard. _join_media_resume() waits for it before the next session."""
        thread = threading.Thread(
            target=self._resume_owned_media, name="murmur-media-resume", daemon=True
        )
        self._media_resume_thread = thread
        try:
            thread.start()
        except RuntimeError:
            self._media_resume_thread = None
            self._resume_owned_media()

    def _join_media_resume(self) -> None:
        """Finish the stop path's resume so it cannot overlap the next pause."""
        thread = self._media_resume_thread
        self._media_resume_thread = None
        if thread is not None:
            thread.join()

    def _can_cancel(self) -> bool:
        """Whether the current session can still be discarded before delivery."""
        return self._get_cancel_session() is not None

    def _get_cancel_session(self) -> int | None:
        """Capture the session id before a tray request leaves the UI thread.

        The tray and overlay hold ids, not Session objects, so both UI cancel
        paths share one `_on_recording_cancel(session_id)` signature.
        """
        with self._recording_stop_lock:
            session = self._session
            if (
                session is not None
                and session.cancellable
                and not session.cancelled.is_set()
            ):
                return session.id
            return None

    def _can_restart_to_update(self) -> bool:
        """Whether a downloaded update can be applied without touching a session."""
        return (
            updater.pending_update() is not None
            and not self._shutdown_event.is_set()
            and self.hotkey_manager.get_state() == HotkeyState.IDLE
        )

    def _restart_to_update(self) -> bool:
        """Hand the downloaded release to Update.exe, then shut down normally.

        The hotkey is blocked in the same step as the idle check, so no dictation
        can start before exit. Returns False, leaving murmur running, when a
        session is active or the update cannot be staged.
        """
        info = updater.pending_update()
        if info is None or self._shutdown_event.is_set():
            return False
        if not self.hotkey_manager.stop_requests_if_idle():
            return False
        try:
            updater.schedule_update(info)
        except Exception as exc:
            self.hotkey_manager.resume_requests()
            diagnostics.error("Could not start update.", exception=exc)
            return False
        self.stop()
        return True

    def _on_recording_cancel(
        self,
        session_id: int | None = None,
        *,
        pending_request: RecordingRequest | None = None,
    ) -> None:
        """Claim cancellation and let the existing stop owner finish teardown.

        `pending_request` is a hotkey stop that arrived before capture committed.
        """
        with self._recording_stop_lock:
            if pending_request is not None and not pending_request.is_active:
                return
            session = self._session
            if (
                session is None
                or not session.cancellable
                or (session_id is not None and session_id != session.id)
            ):
                if (
                    pending_request is not None
                    and (session is None or session.stage is Stage.DONE)
                    and not self._shutdown_event.is_set()
                ):
                    # Startup never began or already backed out; release the hotkey.
                    self.tray.set_status("Ready")
                    self.hotkey_manager.set_idle()
                return
            session.cancelled.set()
            owns_stop = session.claim_stop()
            self.hotkey_manager.set_processing()
            if session.request.capture_committed:
                self.tray.set_status("Cancelled")
                self._show_overlay(CANCELLED)
            # Keep feedback and discard requests ahead of the owner's Ready event.
            self._cancel_live_workers()
        if owns_stop:
            self._finish_recording_stop()

    def _cancel_live_workers(self) -> None:
        """Drop queued work without waiting for model calls on this thread."""
        for worker in (self.live_segmenter, self.live_transcription_worker):
            if worker is not None:
                worker.cancel()

    def _on_recording_stop(self, request: RecordingRequest, committed: bool) -> None:
        """Handle recording stop via hotkey."""
        if not committed:
            self._on_recording_cancel(pending_request=request)
            return
        session = self._session
        # A stop delayed past this request's session no longer owns it.
        if (
            session is not None
            and session.request is request
            and self._claim_recording_stop(session)
        ):
            self._finish_recording_stop()

    def _claim_recording_stop(self, session: Session) -> bool:
        """Allow only one stop path to finalize the current recording."""
        with self._recording_stop_lock:
            return self._session is session and session.claim_stop()

    def _finish_recording_stop(self) -> None:
        """Stop capture and finalize its buffered audio."""
        with self._lifecycle_lock:
            try:
                self._stop_and_finalize_session()
            except TranscriptionCancelledError:
                self._stats("finish", "cancelled")
            except Exception:
                # Any step of finalization may have raised; don't blame capture.
                self._stats("issue", "finalization", "unknown_error")
                self._stats("finish", "failed")
                raise
            finally:
                self._join_media_resume()
                if self._cancel_event.is_set():
                    self._stats("finish", "cancelled")
                # All worker/model work is done before another session is allowed.
                self.live_transcript_accumulator = None
                with self._recording_stop_lock:
                    session = self._session
                    if session is not None:
                        if (
                            session.cancelled.is_set()
                            and not self._shutdown_event.is_set()
                            and session.request.capture_committed
                        ):
                            self._show_overlay(CANCELLED_DONE)
                        session.finish()
                    if not self._shutdown_event.is_set():
                        self.tray.set_status("Ready")
                        self.hotkey_manager.set_idle()

    def _stop_and_finalize_session(self) -> None:
        """Preserve normal stop's drain path and discard deliberately cancelled work."""
        diagnostics.info("Recording stopped.")
        if not self._cancel_event.is_set():
            self.tray.set_status("Finalizing...")
        finalization_started_at = time.perf_counter()

        try:
            audio_data = self.recorder.stop_recording()
            if audio_data is not None:
                self._stats("update", capture_seconds=audio_data.duration)
                # Audio can come back after a mid-recording mic error; keep that visible.
                self._stats(
                    "stage",
                    "capture",
                    "failed" if self._capture_failed() else "success",
                    audio_data.duration,
                )
            if audio_data is not None and not self._cancel_event.is_set():
                self._show_overlay(PROCESSING)
            # Resume media if it was playing before recording, without
            # holding up transcription.
            self._start_media_resume()
        finally:
            if self._cancel_event.is_set():
                self._cancel_live_workers()
            try:
                self._stop_live_segmentation()
            finally:
                self._stop_live_transcription()
        check_cancelled(self._cancel_event)

        if audio_data is not None:
            self._finalize_recording(
                audio_data,
                finalization_started_at=finalization_started_at,
            )
        else:
            self._stats("issue", "capture", "no_audio", category="routing")
            self._stats(
                "finish",
                "failed" if self._capture_failed() else "no_speech",
            )
            diagnostics.warning("No audio data captured.")
            self._show_overlay(ERROR, OVERLAY_NO_AUDIO)

    def _capture_failed(self) -> bool:
        session = self._session
        return session is not None and session.capture_error

    def _on_recording_limit_reached(
        self, duration_seconds: float, *, session: Session
    ) -> None:
        """Handle the recorder reaching max duration from the audio callback."""
        with self._recording_stop_lock:
            # One worker per session; the worker still has to win the stop claim.
            if self._session is not session or session.limit_stop_started:
                return
            session.limit_stop_started = True

        thread = threading.Thread(
            target=self._handle_recording_limit_reached,
            args=(duration_seconds,),
            kwargs={"session": session},
            daemon=True,
        )
        thread.start()

    def _handle_recording_limit_reached(
        self, duration_seconds: float, *, session: Session
    ) -> None:
        """Notify the user and finalize a recording stopped by the duration cap."""
        if not self._claim_recording_stop(session):
            return
        diagnostics.info(
            "Maximum recording duration reached. Finalizing recording.",
            duration_s=duration_seconds,
        )
        session.limit_stop_seconds = duration_seconds
        self.hotkey_manager.set_processing()
        self._finish_recording_stop()

    def _on_capture_error(self, message: str, *, session: Session) -> None:
        """Finalize buffered audio after a microphone stream stops unexpectedly."""
        if not self._claim_recording_stop(session):
            return
        session.capture_error = True
        self._stats("issue", "capture", "capture_failed")
        diagnostics.warning("Recording ended early; finalizing captured audio.")
        self.tray.set_status("Microphone error")
        self.hotkey_manager.set_processing()
        self._finish_recording_stop()

    def _finalize_recording(
        self,
        audio_data: AudioData,
        *,
        finalization_started_at: float,
    ) -> None:
        """Finalize stop-time output from the live transcript, or fall back offline."""
        check_cancelled(self._cancel_event)
        if audio_data.input_overflowed:
            diagnostics.warning(
                "Microphone input overflow; some audio was lost. "
                "Finalizing captured audio; transcript may be incomplete."
            )
        self._stats("update", reached_transcription=True, transcription_route="live")
        session = self._session
        degraded_reason = session.live_degraded_reason if session is not None else None
        if degraded_reason is not None:
            self._stats("update", error_fallback=True)
            self._stats("issue", "live_whisper", "live_degraded")
            diagnostics.warning(
                "Live transcription degraded. Recomputing final transcript from the full recording."
            )
            self._process_audio(
                audio_data,
                finalization_started_at=finalization_started_at,
            )
            return

        with observe_transcription(self._stats_observer()):
            live_transcript = self._get_live_transcript()
        if not live_transcript.text:
            self._stats("issue", "live_whisper", "live_empty", category="routing")
            self._process_audio(
                audio_data,
                finalization_started_at=finalization_started_at,
            )
            return

        self.hotkey_manager.set_processing()
        try:
            self._complete_transcription(
                audio_data,
                live_transcript,
                finalization_started_at=finalization_started_at,
                live_segment_metrics=self._get_live_segment_metrics(),
            )
        except Exception:
            # Report before set_idle so a new session cannot be replaced.
            self._show_overlay(ERROR, OVERLAY_TRANSCRIPTION_FAILED)
            raise

    def _process_audio(
        self,
        audio_data: AudioData,
        *,
        finalization_started_at: float,
    ) -> None:
        """Process recorded audio through transcription."""
        self.hotkey_manager.set_processing()

        diagnostics.info("Processing audio...", duration_s=audio_data.duration)

        try:
            self._stats("update", reached_transcription=True)
            with observe_transcription(self._stats_observer()):
                transcript = self._transcribe_audio(audio_data)
            self._complete_transcription(
                audio_data,
                transcript,
                finalization_started_at=finalization_started_at,
                live_segment_metrics=LiveSegmentMetrics.empty(),
            )

        except TranscriptionCancelledError:
            raise
        except Exception:
            check_cancelled(self._cancel_event)
            # The transcriber already recorded failures it re-raises; don't double-count.
            self._stats(
                "issue_once",
                "offline_whisper",
                "whisper_failed",
                covered_by=("local_cleanup_failed",),
            )
            self._stats("finish", "failed")
            diagnostics.error("Transcription failed.")
            self._show_overlay(ERROR, OVERLAY_TRANSCRIPTION_FAILED)

    def _transcribe_audio(self, audio_data: AudioData) -> FinalTranscript:
        """Transcribe audio through VAD segments with a full-clip fallback."""
        check_cancelled(self._cancel_event)
        segmenter = self._get_segmenter(audio_data.sample_rate)
        if segmenter is None:
            self._stats("update", transcription_route="full_clip", error_fallback=True)
            self._stats("issue", "offline_segmentation", "vad_unavailable")
            diagnostics.warning("VAD unavailable. Falling back to full clip.")
            return self.transcriber.transcribe(
                audio_data, cancel_event=self._cancel_event
            )

        segmentation_started = time.perf_counter()
        try:
            segments = segmenter.segment_audio(audio_data.audio)
        except Exception as exc:
            self._stats(
                "stage",
                "offline_segmentation",
                "failed",
                time.perf_counter() - segmentation_started,
            )
            self._stats("issue", "offline_segmentation", "vad_error")
            self._stats("update", transcription_route="full_clip", error_fallback=True)
            diagnostics.warning(
                "VAD segmentation failed. Falling back to full clip.", exception=exc
            )
            check_cancelled(self._cancel_event)
            return self.transcriber.transcribe(
                audio_data, cancel_event=self._cancel_event
            )

        check_cancelled(self._cancel_event)

        self._stats(
            "stage",
            "offline_segmentation",
            "success",
            time.perf_counter() - segmentation_started,
        )

        if not segments:
            self._stats("update", transcription_route="full_clip")
            self._stats(
                "issue", "offline_segmentation", "vad_no_segments", category="routing"
            )
            diagnostics.warning(
                "No VAD speech segments detected. Falling back to full clip."
            )
            return self.transcriber.transcribe(
                audio_data, cancel_event=self._cancel_event
            )

        diagnostics.info("Detected speech segments", count=len(segments))
        self._stats("update", transcription_route="offline_segmented")
        for index, segment in enumerate(segments):
            diagnostics.debug("Segment", segment_id=index, duration_s=segment.duration)

        return self.transcriber.transcribe_segments(
            segments, debug=True, cancel_event=self._cancel_event
        ).final

    def _get_live_transcript(self) -> FinalTranscript:
        """Return the finalized live transcript accumulated during recording."""
        if self.live_transcript_accumulator is None:
            return FinalTranscript("")

        chunks = self.live_transcript_accumulator.ordered_chunks()
        if not chunks:
            return FinalTranscript("")

        return self.transcriber.finalize_segment_texts(
            [chunk.text for chunk in chunks], cancel_event=self._cancel_event
        )

    def _get_live_segment_metrics(self) -> LiveSegmentMetrics:
        """Return live segment metrics for chunks that contributed text."""
        if self.live_transcript_accumulator is None:
            return LiveSegmentMetrics.empty()

        return self.live_transcript_accumulator.get_metrics()

    def _complete_transcription(
        self,
        audio_data: AudioData,
        transcript: FinalTranscript,
        *,
        finalization_started_at: float,
        live_segment_metrics: LiveSegmentMetrics,
    ) -> None:
        """Finish clipboard, overlay, and logging for a completed transcript."""
        text = transcript.text
        with self._recording_stop_lock:
            check_cancelled(self._cancel_event)
            session = self._session
            if session is None or not session.claim_delivery():
                return
        if not text:
            self._stats("finish", "no_speech")
            diagnostics.warning("No speech detected.")
            if not self._shutdown_event.is_set():
                self._show_overlay(ERROR, OVERLAY_NO_SPEECH)
            return

        # A newer delivery supersedes the previous retry, even if it also fails.
        with self._recording_stop_lock:
            self._clear_pending_copy()
        clipboard_started = time.perf_counter()
        copied = copy_to_clipboard(text)
        if not copied and not self._shutdown_event.wait(0.1):
            copied = copy_to_clipboard(text)
        runtime = time.perf_counter() - finalization_started_at
        self._stats(
            "stage",
            "clipboard",
            "success" if copied else "failed",
            time.perf_counter() - clipboard_started,
        )
        if not copied:
            self._stats("issue", "clipboard", "clipboard_failed")
        self._stats(
            "finish",
            "success" if copied else "failed",
            final_word_count=len(text.split()),
            stop_to_clipboard_seconds=runtime if copied else None,
        )
        log_entry = self.logger.log(
            audio_data,
            text,
            cleanup_input=transcript.cleanup_input,
            cleanup_status=transcript.cleanup_status,
            cleanup_model=transcript.cleanup_model,
            session_id=getattr(self._stats_collector(), "session_id", None),
        )
        if self._shutdown_event.is_set():
            return

        if copied:
            diagnostics.info("Finalized; copied to clipboard.", elapsed_s=runtime)
            self._log_live_segment_metrics(live_segment_metrics)
            self._show_overlay(
                SUCCESS, _copied_message(session, audio_data, transcript)
            )
            return

        diagnostics.error("Finalized; failed to copy to clipboard.", elapsed_s=runtime)
        self._offer_copy_retry(
            session.id, text, _copied_message(session, audio_data, transcript)
        )
        self._log_live_segment_metrics(live_segment_metrics)
        if log_entry is not None:
            diagnostics.info("The transcript was saved to training data.")

    def _get_pending_copy(self) -> int | None:
        pending = self._pending_copy
        return pending.session_id if pending is not None else None

    def _clear_pending_copy(self) -> None:
        """Called under the session lock. Wake the expiry worker immediately."""
        if self._pending_copy is not None:
            self._pending_copy.cleared.set()
            self._pending_copy = None
            if not self._shutdown_event.is_set():
                self.tray.refresh_menu()

    def _offer_copy_retry(self, session_id: int, text: str, message: str) -> None:
        with self._recording_stop_lock:
            if self._shutdown_event.is_set():
                return
            pending = _PendingCopy(session_id, text, message)
            self._pending_copy = pending
            self._show_overlay(RECOVERY, OVERLAY_CLIPBOARD_FAILED)
            threading.Thread(
                target=self._expire_copy,
                args=(session_id, pending.cleared),
                daemon=True,
            ).start()
            self.tray.refresh_menu()

    def _expire_copy(self, session_id: int, cleared: threading.Event) -> None:
        if cleared.wait(COPY_RECOVERY_SECONDS - COPY_WARNING_SECONDS):
            return
        with self._recording_stop_lock:
            if (
                self._pending_copy is None
                or self._pending_copy.session_id != session_id
            ):
                return
            self._pending_copy.expiring = True
            if session_id == self._last_session_id:
                self._show_overlay(RECOVERY, "Expires soon")
        if not cleared.wait(COPY_WARNING_SECONDS):
            with self._recording_stop_lock:
                if self._get_pending_copy() == session_id:
                    self._dismiss_copy(session_id)

    def _dismiss_copy(self, session_id: int) -> None:
        self._clear_pending_copy()
        if session_id == self._last_session_id:
            self._show_overlay(HIDDEN)

    def _on_recovery(self, session_id: int, retry: bool = True) -> None:
        """Handle the pill and tray without blocking either UI on Windows."""
        with self._recording_stop_lock:
            pending = self._pending_copy
            if pending is None or pending.session_id != session_id:
                return
            # Windows cannot cancel a clipboard write. Keep its result visible.
            if pending.retrying:
                return
            if not retry:
                self._dismiss_copy(session_id)
                return
            pending.retrying = True
            threading.Thread(
                target=self._retry_copy, args=(session_id,), daemon=True
            ).start()

    def _retry_copy(self, session_id: int) -> None:
        # Serialize with delivery so a late retry cannot overwrite a newer copy.
        with self._lifecycle_lock:
            pending = self._pending_copy
            if (
                pending is None
                or pending.session_id != session_id
                or self._shutdown_event.is_set()
            ):
                return
            copied = copy_to_clipboard(pending.text)
            with self._recording_stop_lock:
                if self._pending_copy is not pending:
                    return
                pending.retrying = False
                if copied:
                    self._clear_pending_copy()
                    if session_id == self._last_session_id:
                        self._show_overlay(SUCCESS, pending.success_message)
                elif session_id == self._last_session_id and not pending.expiring:
                    self._show_overlay(RECOVERY, "Still couldn't copy")
                self.tray.show_retry_result(copied)

    def _show_overlay(self, state: str, message: str = "") -> None:
        """Mirror session state without affecting dictation."""
        try:
            if self._shutdown_event.is_set():
                return
            from .settings_gui import request_overlay_state

            request_overlay_state(state, self._last_session_id, message)
        except Exception:
            diagnostics.error("Recording overlay request failed.")

    def _close_overlay(self) -> None:
        """Hide and release the overlay window, if one was started."""
        try:
            from .settings_gui import close_overlay

            close_overlay()
        except Exception:
            diagnostics.error("Recording overlay cleanup failed.")

    def _log_live_segment_metrics(self, metrics: LiveSegmentMetrics) -> None:
        diagnostics.info(
            "Live segments:",
            count=metrics.segment_count,
            avg_latency_s=metrics.latency_avg_seconds,
            max_latency_s=metrics.latency_max_seconds,
        )

    def _get_segmenter(self, sample_rate: int) -> WebRTCVADSegmenter | None:
        """Return a cached segmenter, or disable VAD if initialization fails."""
        if self._vad_disabled:
            return None

        if self.segmenter is not None and self.segmenter.sample_rate == sample_rate:
            return self.segmenter

        try:
            self.segmenter = self._build_segmenter(sample_rate)
        except Exception as exc:
            self.segmenter = None
            self._vad_disabled = True
            diagnostics.debug("VAD initialization failed.", exception=exc)
            return None

        return self.segmenter

    def _build_segmenter(self, sample_rate: int) -> WebRTCVADSegmenter:
        """Create a VAD segmenter using the current application config."""
        return WebRTCVADSegmenter(settings=self._build_vad_settings(sample_rate))

    def _start_live_segmentation(self) -> None:
        """Start live VAD segmentation if the runtime supports it."""
        self._stop_live_segmentation()

        if self._live_vad_disabled:
            diagnostics.warning("Live VAD unavailable. Live segmentation disabled.")
            return

        try:
            worker = self._build_live_segmenter(self.recorder.sample_rate)
        except Exception as exc:
            self._live_vad_disabled = True
            diagnostics.warning("Live VAD unavailable.", exception=exc)
            self.recorder.set_block_callback(None)
            self.recorder.set_block_callback_error_handler(None)
            return

        worker.start()
        self.live_segmenter = worker
        self.recorder.set_block_callback_error_handler(
            self._on_live_block_callback_error
        )
        self.recorder.set_block_callback(
            worker.submit_audio_block, replay_buffered=True
        )

    def _stop_live_segmentation(self) -> None:
        """Detach and stop the live segmentation worker."""
        self.recorder.set_block_callback(None)
        self.recorder.set_block_callback_error_handler(None)

        if self.live_segmenter is None:
            return

        self.live_segmenter.stop()
        self.live_segmenter = None

    def _start_live_transcription(self) -> None:
        """Start the serial live transcription worker and transcript accumulator."""
        self._stop_live_transcription()

        self.live_transcript_accumulator = TranscriptAccumulator()
        worker = LiveTranscriptionWorker(
            transcriber=self.transcriber,
            accumulator=self.live_transcript_accumulator,
            on_segment_queued=self._on_live_segment_queued,
            on_segment_failed=self._on_live_segment_failed,
            on_segment_transcribed=self._on_live_segment_transcribed,
            on_chunk_appended=self._on_live_chunk_appended,
            on_worker_degraded=self._on_live_pipeline_degraded,
            observer=self._stats_observer(),
        )
        worker.start()
        self.live_transcription_worker = worker

    def _stop_live_transcription(self) -> None:
        """Stop the background live transcription worker."""
        if self.live_transcription_worker is None:
            return

        worker = self.live_transcription_worker
        if worker.is_degraded():
            self._on_live_pipeline_degraded(
                worker.get_last_error() or "Live transcription degraded"
            )

        worker.stop()
        self.live_transcription_worker = None

    def _build_live_segmenter(self, sample_rate: int) -> LiveVADSegmentationWorker:
        """Create the live VAD worker using the current application config."""
        return LiveVADSegmentationWorker(
            settings=self._build_vad_settings(sample_rate),
            on_segment=self._on_live_segment_ready,
            on_worker_degraded=self._on_live_pipeline_degraded,
        )

    def _build_vad_settings(self, sample_rate: int) -> VADSettings:
        """Return the shared VAD runtime settings for this sample rate."""
        return VADSettings.from_app_config(self.config, sample_rate=sample_rate)

    def _on_live_segment_ready(self, segment: LiveSpeechSegment) -> None:
        """Emit debug logging and queue sealed live segments for transcription."""
        diagnostics.debug(
            "Live segment sealed",
            segment_id=segment.segment_id,
            duration_s=segment.duration,
        )

        if self.live_transcription_worker is not None:
            self.live_transcription_worker.submit_segment(segment)

    def _on_live_segment_queued(self, segment: LiveSegmentLike) -> None:
        """Emit debug logging when a live segment is queued for transcription."""
        diagnostics.debug(
            "Live segment queued",
            segment_id=segment.segment_id,
            duration_s=segment.duration,
        )

    def _on_live_segment_transcribed(self, chunk: TranscriptChunk) -> None:
        """Emit debug logging when a live segment finishes transcribing."""
        diagnostics.debug(
            "Live segment transcribed",
            segment_id=chunk.segment_id,
            elapsed_s=chunk.latency_seconds,
        )

    def _on_live_chunk_appended(
        self, chunk: TranscriptChunk, current_text: str
    ) -> None:
        """Emit debug logging when transcript text is appended in segment order."""
        diagnostics.debug("Live transcript appended", segment_id=chunk.segment_id)

    def _on_live_segment_failed(
        self,
        segment: LiveSegmentLike,
        exc: Exception,
        attempt_count: int,
    ) -> None:
        """Emit debug logging when live transcription permanently fails for a segment."""
        diagnostics.warning(
            "Live segment failed",
            segment_id=segment.segment_id,
            attempts=attempt_count,
            exception=exc,
        )

    def _on_live_pipeline_degraded(self, message: str) -> None:
        """Mark the live pipeline degraded and record it once per recording."""
        session = self._session
        if session is None or session.live_degraded_reason is not None:
            return

        session.live_degraded_reason = message
        diagnostics.warning("Live processing degraded. Full recording preserved.")

    def _on_live_block_callback_error(self, exc: Exception) -> None:
        """Handle a recorder block callback failure during live segmentation."""
        diagnostics.error("Live audio callback failed.", exception=exc)
        self._on_live_pipeline_degraded("Live audio callback failed.")

    def _on_state_change(self, state: HotkeyState) -> None:
        """Handle state changes."""
        # State logging is handled in other methods


def main() -> None:
    """Main entry point for the application."""
    # The console script enters here directly; run.py has usually started this.
    capture_build_info_in_background()
    diagnostics.info("Starting murmur...")
    app = None
    tray_thread = None
    tray_error = None
    tray_done = threading.Event()

    def run_tray() -> None:
        nonlocal tray_error
        try:
            app.tray.run()  # ty: ignore[missing-union-attribute]
        except BaseException as exc:
            # Forward worker failures to the entrypoint's normal exit handling.
            tray_error = exc
        finally:
            tray_done.set()

    try:
        app = MurmurApp(preload_model=True)
        app.start()

        if sys.platform == "win32":
            # Keep native GetMessage off the thread that handles console signals.
            tray_thread = threading.Thread(target=run_tray, name="murmur-tray")
            tray_thread.start()
            while not tray_done.wait(timeout=0.1):
                pass
            if tray_error is not None:
                raise tray_error
        else:
            # Other tray backends may require the main thread.
            app.tray.run()

    except KeyboardInterrupt:
        diagnostics.info("\nInterrupted by user.")
    except Exception as e:
        diagnostics.error("Fatal error.", exception=e)
        sys.exit(1)
    finally:
        try:
            if app is not None:
                app.stop()
        finally:
            if tray_thread is not None and tray_thread.ident is not None:
                tray_thread.join()


if __name__ == "__main__":
    main()
