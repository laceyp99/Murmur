import _thread
import importlib.metadata
import io
import json
import runpy
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from src.config import DEFAULT_CONFIG, StartupNotice
from src.hotkey import HotkeyManager, HotkeyState, RecordingRequest
from src.session import Session, Stage

main_module = pytest.importorskip("src.main")
AudioData = main_module.AudioData
FinalTranscript = main_module.FinalTranscript
MurmurApp = main_module.MurmurApp
VADSettings = main_module.VADSettings


@pytest.fixture(autouse=True)
def overlay_calls(monkeypatch):
    """Capture overlay requests so tests never start the real Tk UI thread."""
    settings_gui = pytest.importorskip("src.settings_gui")
    monkeypatch.setattr(main_module, "get_usage_stats", lambda: None)
    monkeypatch.setattr(main_module, "capture_build_info_in_background", lambda: None)
    calls = []
    monkeypatch.setattr(
        settings_gui,
        "request_overlay_state",
        lambda state, session=None, message="": calls.append((state, session, message)),
    )
    monkeypatch.setattr(settings_gui, "close_overlay", lambda: calls.append("close"))
    return calls


class FakeSegmenter:
    def __init__(self, segments=None, error=None, sample_rate=16000):
        self.sample_rate = sample_rate
        self._segments = list(segments or [])
        self._error = error
        self.calls = []

    def segment_audio(self, audio):
        self.calls.append(audio.copy())
        if self._error is not None:
            raise self._error
        return list(self._segments)


class FakeTranscriber:
    def __init__(self):
        self.segment_calls = []
        self.audio_calls = []
        self.live_segment_calls = []
        self.finalize_calls = []
        self.finalize_segment_calls = []
        self.load_model_calls = 0
        self.warm_llm_post_processor_calls = 0

    def transcribe_segments(self, segments, debug=False, *, cancel_event=None):
        self.segment_calls.append({"segments": list(segments), "debug": debug})
        return SimpleNamespace(final=FinalTranscript("Segmented text."))

    def transcribe(self, audio_data, *, cancel_event=None):
        self.audio_calls.append(audio_data)
        return FinalTranscript("Fallback text.")

    def transcribe_segment(self, segment):
        self.live_segment_calls.append(segment)
        return f"live-{segment.segment_id}"

    def finalize_text(self, text):
        self.finalize_calls.append(text)
        if not text:
            return FinalTranscript("")
        return FinalTranscript(f"FINAL:{text}", text, "success")

    def finalize_segment_texts(self, segment_texts, *, cancel_event=None):
        segment_texts = list(segment_texts)
        self.finalize_segment_calls.append(segment_texts)
        return self.finalize_text(" ".join(segment_texts))

    def load_model(self):
        self.load_model_calls += 1

    def warm_llm_post_processor(self):
        self.warm_llm_post_processor_calls += 1
        return True

    def get_device_info(self):
        return {"device": "cpu"}


class FakeConfig:
    vad_aggressiveness = 1
    vad_padding_ms = 500
    vad_silence_duration_ms = 400
    ollama_enabled = False
    ollama_preload_model = True
    start_with_windows = False


def make_app(segmenter, transcriber, config=None):
    app = MurmurApp.__new__(MurmurApp)
    app.segmenter = segmenter
    app.tray = FakeTray()
    app.live_segmenter = None
    app.live_transcription_worker = None
    app.live_transcript_accumulator = None
    app.transcriber = transcriber
    app.config = config or FakeConfig()
    app._vad_disabled = False
    app._live_vad_disabled = False
    app._recording_stop_lock = threading.RLock()
    app._lifecycle_lock = threading.RLock()
    app._shutdown_event = threading.Event()
    app._media_pause_thread = None
    app._media_resume_thread = None
    app._ollama_warmup_thread = None
    # A recording session whose capture already committed and is not stopping.
    app._last_session_id = 0
    app._session = Session(0, committed_request())
    return app


def committed_request() -> RecordingRequest:
    """Stand in for a hotkey attempt whose capture already started."""
    request = RecordingRequest()
    request.commit_capture()
    return request


def stop_current(app) -> None:
    """Stop the current session the way a post-commit hotkey press does."""
    app._on_recording_stop(app._session.request, True)


class FakeRecorder:
    def __init__(self, audio_data):
        self.audio_data = audio_data
        self.stop_calls = 0
        self.sample_rate = 16000
        self.block_callback = None
        self.block_callback_error_handler = None
        self.recording_limit_callback = None
        self.close_calls = 0

    def prepare(self):
        return False

    def close(self):
        self.close_calls += 1

    def stop_recording(self):
        self.stop_calls += 1
        return self.audio_data

    def set_block_callback(self, callback, *, replay_buffered=False):
        self.block_callback = callback

    def set_block_callback_error_handler(self, handler):
        self.block_callback_error_handler = handler

    def set_recording_limit_callback(self, callback):
        self.recording_limit_callback = callback


class FakeTray:
    def __init__(self):
        self.statuses = []

    def set_status(self, status):
        self.statuses.append(status)


class FakeLogger:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.entries = []
        self.cleanup_details = []

    def log(self, audio_data, text, **cleanup):
        if not self.enabled:
            return None
        self.entries.append((audio_data, text))
        self.cleanup_details.append(cleanup)
        return self.entries[-1]

    def is_enabled(self):
        return self.enabled

    def get_log_directory(self):
        return "C:/murmur/training_data"

    def get_entry_count(self):
        return 0

    def get_total_duration(self):
        return 0.0


class FakeHotkeyManager:
    def __init__(self):
        self.processing_calls = 0
        self.idle_calls = 0
        self.request = None

    def set_processing(self):
        self.processing_calls += 1

    def set_idle(self):
        self.idle_calls += 1

    def stop_requests(self):
        if self.request is not None:
            self.request.request_stop()
        return self.request


class FakeStartupConfig:
    def __init__(self, hotkey, startup_notice=None):
        self.hotkey = hotkey
        self.model_name = "small"
        self.start_with_windows = False
        self.ollama_enabled = False
        self.ollama_preload_model = True
        self.set_calls = []
        self.added_notices = []
        self._startup_notice = startup_notice

    def set(self, key, value):
        self.set_calls.append((key, value))
        setattr(self, key, value)

    def get_startup_notice(self):
        return self._startup_notice

    def add_setting_repair(self, key, saved, now, reason="was invalid"):
        self.added_notices.append((key, saved, now, reason))


class FakeStartupHotkeyManager:
    def __init__(self, config, should_succeed):
        self.config = config
        self.should_succeed = should_succeed
        self.register_calls = []

    def register(self, on_start=None, on_stop=None, on_state_change=None):
        self.register_calls.append(self.config.hotkey)
        return self.should_succeed(self.config.hotkey)

    def unregister(self):
        return None


class FakeMediaController:
    def __init__(self):
        self.play_calls = 0

    def play(self, source_id):
        self.play_calls += 1
        return True


def make_audio_data():
    audio = np.array([0.1, -0.3, 0.2], dtype=np.float32)
    return AudioData(audio=audio, sample_rate=16000, duration=len(audio) / 16000)


def make_start_app(config, hotkey_manager):
    app = MurmurApp.__new__(MurmurApp)
    app.config = config
    app.hotkey_manager = hotkey_manager
    app.transcriber = FakeTranscriber()
    app.logger = FakeLogger()
    app._running = False
    app._session = None
    app.recorder = FakeRecorder(None)
    app._shutdown_event = threading.Event()
    app._ollama_warmup_thread = None
    app._on_recording_start = lambda: None
    app._on_recording_stop = lambda: None
    app._on_state_change = lambda state: None
    return app


def test_transcribe_audio_uses_vad_segments_when_available():
    segment = SimpleNamespace(duration=0.35)
    segmenter = FakeSegmenter(segments=[segment])
    transcriber = FakeTranscriber()
    app = make_app(segmenter, transcriber)

    transcript = app._transcribe_audio(make_audio_data())

    assert transcript.text == "Segmented text."
    assert len(segmenter.calls) == 1
    assert len(transcriber.segment_calls) == 1
    assert transcriber.segment_calls[0]["segments"] == [segment]
    assert transcriber.segment_calls[0]["debug"] is True
    assert transcriber.audio_calls == []


def test_transcribe_audio_falls_back_when_vad_returns_no_segments():
    segmenter = FakeSegmenter(segments=[])
    transcriber = FakeTranscriber()
    app = make_app(segmenter, transcriber)
    audio_data = make_audio_data()

    transcript = app._transcribe_audio(audio_data)

    assert transcript.text == "Fallback text."
    assert len(transcriber.segment_calls) == 0
    assert transcriber.audio_calls == [audio_data]


def test_transcribe_audio_falls_back_when_vad_raises():
    segmenter = FakeSegmenter(error=RuntimeError("vad unavailable"))
    transcriber = FakeTranscriber()
    app = make_app(segmenter, transcriber)
    audio_data = make_audio_data()

    transcript = app._transcribe_audio(audio_data)

    assert transcript.text == "Fallback text."
    assert len(transcriber.segment_calls) == 0
    assert transcriber.audio_calls == [audio_data]


def test_transcribe_audio_disables_vad_when_segmenter_init_fails(monkeypatch):
    init_attempts = []

    def raising_segmenter(*args, **kwargs):
        init_attempts.append(kwargs)
        raise RuntimeError("missing webrtcvad")

    monkeypatch.setattr(main_module, "WebRTCVADSegmenter", raising_segmenter)

    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    audio_data = make_audio_data()

    first_text = app._transcribe_audio(audio_data)
    second_text = app._transcribe_audio(audio_data)

    assert first_text.text == "Fallback text."
    assert second_text.text == "Fallback text."
    assert len(init_attempts) == 1
    assert len(transcriber.segment_calls) == 0
    assert transcriber.audio_calls == [audio_data, audio_data]


def test_get_segmenter_builds_from_vad_config(monkeypatch):
    segmenter = FakeSegmenter(sample_rate=44100)
    captured_settings = None

    def build_segmenter(*, settings):
        nonlocal captured_settings
        captured_settings = settings
        return segmenter

    config = SimpleNamespace(
        vad_aggressiveness=2,
        vad_padding_ms=550,
        vad_silence_duration_ms=650,
    )
    app = make_app(segmenter=None, transcriber=FakeTranscriber(), config=config)

    monkeypatch.setattr(main_module, "WebRTCVADSegmenter", build_segmenter)

    built_segmenter = app._get_segmenter(44100)

    assert built_segmenter is segmenter
    assert captured_settings == VADSettings(
        sample_rate=44100,
        aggressiveness=2,
        start_padding_ms=330,
        end_padding_ms=550,
        silence_duration_ms=650,
    )


def test_on_live_segment_ready_queues_segment_for_background_transcription():
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app._start_live_transcription()
    segment = SimpleNamespace(
        segment_id=3,
        start_sample=1600,
        end_sample=3200,
        duration=0.1,
        audio=np.ones(1600, dtype=np.float32),
        sample_rate=16000,
    )

    app._on_live_segment_ready(segment)
    app._stop_live_transcription()

    assert [
        queued_segment.segment_id for queued_segment in transcriber.live_segment_calls
    ] == [3]
    assert app.live_transcript_accumulator.get_text() == "live-3"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("registry_fails", [False, True])
def test_init_preloads_whisper_and_reconciles_autostart(
    monkeypatch, enabled, registry_fails, capsys, tmp_path
):
    fake_transcriber = FakeTranscriber()
    fake_recorder = FakeRecorder(audio_data=None)
    fake_config = SimpleNamespace(
        ollama_enabled=True,
        ollama_preload_model=True,
        start_with_windows=enabled,
        diagnostic_logging=True,
        diagnostic_debug=False,
    )
    monkeypatch.setenv("APPDATA", str(tmp_path))
    identity_calls = []
    autostart_calls = []

    def apply_autostart(value):
        autostart_calls.append(value)
        if registry_fails:
            raise PermissionError("access denied")

    monkeypatch.setattr(main_module, "set_autostart", apply_autostart)

    monkeypatch.setattr(
        main_module,
        "configure_windows_app_identity",
        lambda: identity_calls.append(True),
    )
    monkeypatch.setattr(main_module, "get_config", lambda: fake_config)
    monkeypatch.setattr(main_module, "AudioRecorder", lambda: fake_recorder)
    monkeypatch.setattr(main_module, "Transcriber", lambda: fake_transcriber)
    monkeypatch.setattr(main_module, "HotkeyManager", lambda: SimpleNamespace())
    monkeypatch.setattr(main_module, "get_logger", lambda: SimpleNamespace())
    monkeypatch.setattr(main_module, "TrayManager", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(main_module, "get_media_controller", lambda: SimpleNamespace())

    try:
        main_module.MurmurApp(preload_model=True)
    finally:
        main_module.diagnostics.configure(enabled=False, debug=False)

    log = (main_module.diagnostics.log_directory() / "murmur.log").read_text(
        encoding="utf-8"
    )
    assert "Preloading Whisper model" in log
    assert "Initializing dictation services" not in log
    assert ("Could not sync Start with Windows" in log) is registry_fails
    assert "access denied" not in log

    assert fake_transcriber.load_model_calls == 1
    assert fake_transcriber.warm_llm_post_processor_calls == 0
    assert identity_calls == [True]
    assert autostart_calls == [enabled]
    assert (
        "Could not sync Start with Windows" in capsys.readouterr().out
    ) is registry_fails


def test_start_is_ready_while_ollama_warmup_is_blocked(overlay_calls):
    config = FakeStartupConfig(DEFAULT_CONFIG["hotkey"])
    config.ollama_enabled = True
    manager = FakeStartupHotkeyManager(config, lambda hotkey: True)
    app = make_start_app(config, manager)
    warmup_started = threading.Event()
    release_warmup = threading.Event()
    warmup_finished = threading.Event()

    def blocked_warmup():
        warmup_started.set()
        release_warmup.wait(timeout=5)
        warmup_finished.set()
        return False

    app.transcriber.warm_llm_post_processor = blocked_warmup
    try:
        app.start()

        # A synchronous warmup would only return after its wait timed out.
        assert not warmup_finished.is_set()
        assert manager.register_calls == [DEFAULT_CONFIG["hotkey"]]
        assert overlay_calls == [(main_module.HIDDEN, 0, "")]
        assert warmup_started.wait(timeout=5)
    finally:
        release_warmup.set()


@pytest.mark.parametrize(
    ("ollama_enabled", "ollama_preload_model"), [(False, True), (True, False)]
)
def test_start_skips_ollama_warmup_when_not_configured(
    ollama_enabled, ollama_preload_model
):
    config = FakeStartupConfig(DEFAULT_CONFIG["hotkey"])
    config.ollama_enabled = ollama_enabled
    config.ollama_preload_model = ollama_preload_model
    app = make_start_app(config, FakeStartupHotkeyManager(config, lambda hotkey: True))

    app.start()

    assert app.transcriber.warm_llm_post_processor_calls == 0


def test_start_live_transcription_replaces_existing_worker():
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)

    app._start_live_transcription()
    first_worker = app.live_transcription_worker
    first_accumulator = app.live_transcript_accumulator
    app._start_live_transcription()

    assert first_worker is not app.live_transcription_worker
    assert first_accumulator is not app.live_transcript_accumulator
    app._stop_live_transcription()


def test_live_transcription_diagnostics_omit_transcript_text(
    capsys, monkeypatch, tmp_path, request
):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    diagnostics = main_module.diagnostics
    diagnostics.configure(enabled=True, debug=True)
    request.addfinalizer(lambda: diagnostics.configure(enabled=False, debug=False))
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    chunk = main_module.TranscriptChunk(
        segment_id=7,
        text="private live chunk",
        latency_seconds=0.42,
    )

    app._on_live_segment_transcribed(chunk)
    app._on_live_chunk_appended(chunk, "private live chunk accumulated")
    app._on_live_segment_failed(
        SimpleNamespace(segment_id=7),
        RuntimeError("private live chunk leaked in exception"),
        2,
    )

    stdout = capsys.readouterr().out
    log = (diagnostics.log_directory() / "murmur.log").read_text(encoding="utf-8")
    assert "Live segment transcribed segment_id=7 elapsed_s=0.42" in log
    assert "Live transcript appended segment_id=7" in log
    assert "Live segment transcribed" not in stdout
    assert "Live segment failed segment_id=7 attempts=2" in stdout
    assert "private live chunk" not in stdout + log
    assert "leaked in exception" not in stdout + log


@pytest.mark.parametrize("warmup_fails", [False, True])
def test_optional_microphone_warmup_precedes_hotkey_registration(
    warmup_fails, overlay_calls
):
    config = FakeStartupConfig(DEFAULT_CONFIG["hotkey"])
    manager = FakeStartupHotkeyManager(config, lambda hotkey: True)
    app = make_start_app(config, manager)
    prepared = []

    def prepare():
        assert manager.register_calls == []
        prepared.append(True)
        if warmup_fails:
            raise OSError("device not ready")
        return True

    app.recorder.prepare = prepare
    app.start()

    assert prepared == [True]
    assert manager.register_calls == [DEFAULT_CONFIG["hotkey"]]
    assert overlay_calls == [(main_module.HIDDEN, 0, "")]


def test_start_recovers_from_invalid_configured_hotkey(monkeypatch, overlay_calls):
    config = FakeStartupConfig("not-a-real-key")
    hotkey_manager = FakeStartupHotkeyManager(
        config, lambda hotkey: hotkey == DEFAULT_CONFIG["hotkey"]
    )
    app = make_start_app(config, hotkey_manager)

    monkeypatch.setattr(
        main_module,
        "is_hotkey_valid",
        lambda hotkey: hotkey == DEFAULT_CONFIG["hotkey"],
    )

    app.start()

    assert hotkey_manager.register_calls == [
        "not-a-real-key",
        DEFAULT_CONFIG["hotkey"],
    ]
    assert config.set_calls == [("hotkey", DEFAULT_CONFIG["hotkey"])]
    assert config.added_notices == [
        ("hotkey", "not-a-real-key", "ctrl+shift+space", "was invalid")
    ]
    assert overlay_calls == [
        (main_module.NOTICE, 0, "Hotkey reset to ctrl+shift+space")
    ]


def test_start_exits_when_valid_hotkey_registration_still_fails(
    monkeypatch, capsys, overlay_calls
):
    config = FakeStartupConfig(DEFAULT_CONFIG["hotkey"])
    hotkey_manager = FakeStartupHotkeyManager(
        config,
        lambda hotkey: False,
    )
    app = make_start_app(config, hotkey_manager)

    monkeypatch.setattr(main_module, "is_hotkey_valid", lambda hotkey: True)
    monkeypatch.setattr(
        main_module.sys,
        "exit",
        lambda code: (_ for _ in ()).throw(SystemExit(code)),
    )

    with pytest.raises(SystemExit) as exc_info:
        app.start()

    assert exc_info.value.code == 1
    assert hotkey_manager.register_calls == [DEFAULT_CONFIG["hotkey"]]
    assert config.set_calls == []
    assert config.added_notices == []
    assert overlay_calls == []
    output = capsys.readouterr().out
    assert "Default hotkey could not be registered" in output


def test_start_preserves_config_recovery_notice_for_settings(overlay_calls):
    config = FakeStartupConfig(
        DEFAULT_CONFIG["hotkey"],
        startup_notice=StartupNotice(
            backup_name="config.corrupt-20260601010101000000.json",
            restored_defaults=True,
        ),
    )
    hotkey_manager = FakeStartupHotkeyManager(config, lambda hotkey: True)
    app = make_start_app(config, hotkey_manager)

    app.start()

    assert hotkey_manager.register_calls == [DEFAULT_CONFIG["hotkey"]]
    assert overlay_calls == [(main_module.HIDDEN, 0, "")]
    assert config.added_notices == []
    assert config.get_startup_notice() is not None


def test_hotkey_pre_dispatch_cancel_does_not_poison_next_attempt(
    monkeypatch, overlay_calls
):
    app = make_stop_app(make_audio_data())
    app._session.finish()
    app.config.pause_media_while_recording = False
    app.recorder.set_capture_error_callback = lambda callback: None
    app.recorder.set_recording_limit_callback = lambda callback: None
    opened, copied, queued = [], [], []
    app.recorder.start_recording = lambda: opened.append(True)
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copied.append(text) or True
    )
    monkeypatch.setattr(app, "_start_live_transcription", lambda: None)
    monkeypatch.setattr(app, "_start_live_segmentation", lambda: None)
    monkeypatch.setattr(app, "_stop_live_transcription", lambda: None)
    monkeypatch.setattr(app, "_stop_live_segmentation", lambda: None)

    class HeldThread:
        def __init__(self, *, target, args):
            self.target = target
            self.args = args

        def start(self):
            queued.append(self)

    real_thread = threading.Thread

    def hold_dispatch(*, target, args=(), **kwargs):
        # Hotkey dispatch passes only target and args; app workers run normally.
        if kwargs:
            return real_thread(target=target, args=args, **kwargs)
        return HeldThread(target=target, args=args)

    monkeypatch.setattr("src.hotkey.threading.Thread", hold_dispatch)
    manager = HotkeyManager.__new__(HotkeyManager)
    manager.config = SimpleNamespace(hotkey="ctrl+shift+space")
    manager._state = HotkeyState.IDLE
    manager._on_start = app._on_recording_start
    manager._on_stop = app._on_recording_stop
    manager._on_state_change = app._on_state_change
    manager._hotkey_registered = False
    manager._removers = []
    manager._guard = None
    manager._lock = threading.Lock()
    manager._request = None
    manager._stopped = False
    app.hotkey_manager = manager

    # Complete one ordinary session so later pending callbacks cannot inherit it.
    manager._on_hotkey_pressed()
    completed_start = queued.pop(0)
    completed_start.target(*completed_start.args)
    manager._on_hotkey_pressed()
    completed_stop = queued.pop(0)
    completed_stop.target(*completed_stop.args)
    assert opened == [True]
    assert copied == ["Fallback text."]
    assert len(app.logger.entries) == 1

    # Hold attempt A's start callback while the real dispatcher records its stop.
    manager._on_hotkey_pressed()
    first_start = queued.pop(0)
    manager._on_hotkey_pressed()
    first_stop = queued.pop(0)
    first_request = first_start.args[0]
    assert first_request.cancelled.is_set()
    first_stop.target(*first_stop.args)
    first_start.target(*first_start.args)

    assert opened == [True]
    assert copied == ["Fallback text."]
    assert len(app.logger.entries) == 1

    # A second delayed attempt is cancelled before either start callback runs.
    manager._on_hotkey_pressed()
    second_start = queued.pop(0)
    manager._on_hotkey_pressed()
    second_stop = queued.pop(0)
    second_stop.target(*second_stop.args)
    assert manager.get_state() == HotkeyState.IDLE
    first_start.target(*first_start.args)
    second_start.target(*second_start.args)
    assert opened == [True]

    # A fresh dispatch gets a new request and completes the normal path.
    manager._on_hotkey_pressed()
    third_start = queued.pop(0)
    third_start.target(*third_start.args)
    assert opened == [True, True]
    assert any(call[0] == main_module.RECORDING for call in overlay_calls)
    manager._on_hotkey_pressed()
    third_stop = queued.pop(0)
    third_stop.target(*third_stop.args)

    assert copied == ["Fallback text.", "Fallback text."]
    assert len(app.logger.entries) == 2
    assert not queued


def test_start_recovers_from_runtime_hotkey_registration_failure(
    monkeypatch, overlay_calls
):
    config = FakeStartupConfig("ctrl+alt+space")
    hotkey_manager = FakeStartupHotkeyManager(
        config,
        lambda hotkey: hotkey == DEFAULT_CONFIG["hotkey"],
    )
    app = make_start_app(config, hotkey_manager)

    monkeypatch.setattr(main_module, "is_hotkey_valid", lambda hotkey: True)

    app.start()

    assert hotkey_manager.register_calls == [
        "ctrl+alt+space",
        DEFAULT_CONFIG["hotkey"],
    ]
    assert config.set_calls == [("hotkey", DEFAULT_CONFIG["hotkey"])]
    assert config.added_notices == [
        ("hotkey", "ctrl+alt+space", "ctrl+shift+space", "couldn't be registered")
    ]
    assert overlay_calls == [
        (main_module.NOTICE, 0, "Hotkey reset to ctrl+shift+space")
    ]


def test_finalize_recording_uses_live_transcript_before_offline_fallback(
    monkeypatch, capsys, overlay_calls
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.live_transcript_accumulator = main_module.TranscriptAccumulator()
    app.live_transcript_accumulator.add_chunk(
        SimpleNamespace(segment_id=0, text="hello world", latency_seconds=0.1)
    )
    app.live_transcript_accumulator.add_chunk(
        SimpleNamespace(segment_id=1, text="again", latency_seconds=99.0)
    )
    app.tray = FakeTray()
    app.logger = FakeLogger()
    app.hotkey_manager = FakeHotkeyManager()

    copied_text = []
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copied_text.append(text) or True
    )
    monkeypatch.setattr(main_module.time, "perf_counter", lambda: 11.25)

    audio_data = make_audio_data()
    app._finalize_recording(audio_data, finalization_started_at=10.0)

    assert copied_text == ["FINAL:hello world again"]
    assert transcriber.audio_calls == []
    assert transcriber.segment_calls == []
    assert transcriber.finalize_segment_calls == [["hello world", "again"]]
    assert transcriber.finalize_calls == ["hello world again"]
    assert overlay_calls == [(main_module.SUCCESS, 0, "")]
    [(logged_audio, logged_text)] = app.logger.entries
    assert logged_audio is audio_data
    assert logged_text == "FINAL:hello world again"
    assert app.logger.cleanup_details == [
        {
            "cleanup_input": "hello world again",
            "cleanup_status": "success",
            "cleanup_model": None,
            "session_id": None,
        }
    ]
    stdout = capsys.readouterr().out
    assert "Live segments: count=2 avg_latency_s=49.55 max_latency_s=99.00" in stdout
    # Readiness belongs to the stop owner after finalization and worker teardown.
    assert app.tray.statuses == []
    assert app.hotkey_manager.processing_calls == 1
    assert app.hotkey_manager.idle_calls == 0


def test_complete_transcription_stdout_omits_transcript_on_success(
    monkeypatch,
    capsys,
    overlay_calls,
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.logger = FakeLogger()

    copied_text = []
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copied_text.append(text) or True
    )
    monkeypatch.setattr(main_module.time, "perf_counter", lambda: 2.2)

    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("private dictated text"),
        finalization_started_at=1.0,
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )

    stdout = capsys.readouterr().out
    assert "Finalized; copied to clipboard. elapsed_s=1.20" in stdout
    assert "Live segments: count=0" in stdout
    assert "private dictated text" not in stdout
    assert copied_text == ["private dictated text"]
    assert overlay_calls == [(main_module.SUCCESS, 0, "")]


@pytest.mark.parametrize(
    ("cleanup_status", "expected_message"),
    [
        ("success", ""),
        ("skipped", ""),
        ("off", ""),
        ("failed", "Copied without cleanup"),
        ("unavailable", "Copied without cleanup"),
    ],
)
def test_copied_overlay_flags_failed_ollama_cleanup(
    monkeypatch, overlay_calls, cleanup_status, expected_message
):
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.logger = FakeLogger()
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda text: True)

    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("text", "text", cleanup_status),
        finalization_started_at=1.0,
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )

    assert overlay_calls == [(main_module.SUCCESS, 0, expected_message)]


@pytest.mark.parametrize(
    ("capture_error", "limit_stop_seconds", "expected_message"),
    [
        (True, None, "Copied; mic disconnected"),
        # A mic loss outranks the limit and the cleanup caveat.
        (True, 300, "Copied; mic disconnected"),
        (False, 300, "Copied; stopped at 5 min limit"),
        (False, 90, "Copied; stopped at 90s limit"),
    ],
)
def test_copied_overlay_names_why_recording_ended_early(
    monkeypatch, overlay_calls, capture_error, limit_stop_seconds, expected_message
):
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.logger = FakeLogger()
    app._session.capture_error = capture_error
    app._session.limit_stop_seconds = limit_stop_seconds
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda text: True)

    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("private dictated text", "private", "failed"),
        finalization_started_at=1.0,
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )

    assert overlay_calls == [(main_module.SUCCESS, 0, expected_message)]


def test_complete_transcription_copies_before_training_data_logging(monkeypatch):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    call_order = []

    class OrderedLogger(FakeLogger):
        def log(self, audio_data, text, **cleanup):
            call_order.append("log")
            return super().log(audio_data, text, **cleanup)

    app.logger = OrderedLogger()

    def copy(text):
        call_order.append("copy")
        return True

    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)
    monkeypatch.setattr(main_module.time, "perf_counter", lambda: 2.2)

    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("private dictated text"),
        finalization_started_at=1.0,
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )

    assert call_order == ["copy", "log"]
    assert len(app.logger.entries) == 1


def test_process_audio_logs_empty_live_segment_metrics_for_offline_fallback(
    monkeypatch,
    capsys,
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.logger = FakeLogger()
    app.tray = FakeTray()
    app.hotkey_manager = FakeHotkeyManager()

    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda text: True)
    monkeypatch.setattr(main_module.time, "perf_counter", lambda: 11.5)

    audio_data = make_audio_data()
    app._process_audio(audio_data, finalization_started_at=10.0)

    stdout = capsys.readouterr().out
    assert "Live segments: count=0" in stdout
    [(logged_audio, logged_text)] = app.logger.entries
    assert logged_audio is audio_data
    assert logged_text == "Fallback text."


def test_complete_transcription_stdout_omits_transcript_on_clipboard_failure(
    monkeypatch,
    capsys,
    overlay_calls,
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.logger = FakeLogger()
    live_segment_metrics = main_module.LiveSegmentMetrics(
        segment_count=2,
        latency_avg_seconds=0.25,
        latency_max_seconds=0.4,
    )

    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda text: False)
    monkeypatch.setattr(main_module.time, "perf_counter", lambda: 2.5)

    audio_data = make_audio_data()
    app._complete_transcription(
        audio_data,
        FinalTranscript("private dictated text"),
        finalization_started_at=1.0,
        live_segment_metrics=live_segment_metrics,
    )

    stdout = capsys.readouterr().out
    assert "Finalized; failed to copy to clipboard. elapsed_s=1.50" in stdout
    assert "Live segments: count=2 avg_latency_s=0.25 max_latency_s=0.40" in stdout
    assert "private dictated text" not in stdout
    assert "The transcript was saved to training data." in stdout
    assert overlay_calls == [(main_module.RECOVERY, 0, "Couldn't copy")]
    [(logged_audio, logged_text)] = app.logger.entries
    assert logged_audio is audio_data
    assert logged_text == "private dictated text"


def test_complete_transcription_clipboard_failure_without_logging_omits_saved_note(
    monkeypatch, capsys, overlay_calls
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.logger = FakeLogger(enabled=False)

    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda text: False)
    monkeypatch.setattr(main_module.time, "perf_counter", lambda: 2.5)

    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("private dictated text"),
        finalization_started_at=1.0,
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )

    assert overlay_calls == [(main_module.RECOVERY, 0, "Couldn't copy")]
    assert "saved to training data" not in capsys.readouterr().out
    assert app.logger.entries == []


def test_process_audio_error_stdout_omits_exception_text(
    monkeypatch, capsys, overlay_calls
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.tray = FakeTray()
    app.hotkey_manager = FakeHotkeyManager()

    def fail_transcription(audio_data):
        raise RuntimeError("private dictated text leaked in exception")

    monkeypatch.setattr(app, "_transcribe_audio", fail_transcription)

    app._process_audio(make_audio_data(), finalization_started_at=10.0)

    stdout = capsys.readouterr().out
    assert "Transcription failed." in stdout
    assert "private dictated text" not in stdout
    assert "leaked in exception" not in stdout
    assert overlay_calls == [(main_module.ERROR, 0, "Transcription failed")]


def test_finalize_recording_falls_back_to_offline_processing_when_live_text_missing(
    monkeypatch,
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    called = []
    audio_data = make_audio_data()

    monkeypatch.setattr(
        app,
        "_process_audio",
        lambda provided_audio, *, finalization_started_at: called.append(
            (provided_audio, finalization_started_at)
        ),
    )

    app._finalize_recording(audio_data, finalization_started_at=10.0)

    assert called == [(audio_data, 10.0)]


def test_finalize_recording_falls_back_to_offline_processing_when_live_pipeline_degraded(
    monkeypatch,
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.live_transcript_accumulator = main_module.TranscriptAccumulator()
    app.live_transcript_accumulator.add_chunk(
        SimpleNamespace(segment_id=0, text="partial live", latency_seconds=0.1)
    )
    app._session.live_degraded_reason = "live segment failed"

    called = []
    audio_data = make_audio_data()
    monkeypatch.setattr(
        app,
        "_process_audio",
        lambda provided_audio, *, finalization_started_at: called.append(
            (provided_audio, finalization_started_at)
        ),
    )

    app._finalize_recording(audio_data, finalization_started_at=10.0)

    assert called == [(audio_data, 10.0)]
    assert transcriber.finalize_calls == []


def test_on_live_pipeline_degraded_marks_app_once_without_user_feedback(
    overlay_calls,
):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)

    app._on_live_pipeline_degraded("worker failed")
    app._on_live_pipeline_degraded("later failure")

    assert app._session.live_degraded_reason == "worker failed"
    assert overlay_calls == []


def test_build_live_segmenter_wires_degradation_callback(monkeypatch):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    captured = {}

    class FakeLiveVADSegmentationWorker:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        main_module,
        "LiveVADSegmentationWorker",
        FakeLiveVADSegmentationWorker,
    )

    worker = app._build_live_segmenter(16000)

    assert isinstance(worker, FakeLiveVADSegmentationWorker)
    assert captured["settings"] == VADSettings.from_app_config(
        app.config,
        sample_rate=16000,
    )
    assert captured["on_segment"] == app._on_live_segment_ready

    captured["on_worker_degraded"]("live VAD failed")

    assert app._session.live_degraded_reason == "live VAD failed"


def test_start_live_segmentation_registers_recorder_callbacks():
    transcriber = FakeTranscriber()
    recorder = FakeRecorder(audio_data=None)
    worker = SimpleNamespace(start_calls=0, submit_audio_block=lambda block: block)

    def start_worker():
        worker.start_calls += 1

    worker.start = start_worker

    app = make_app(segmenter=None, transcriber=transcriber)
    app.recorder = recorder
    app.live_segmenter = None
    app._build_live_segmenter = lambda sample_rate: worker

    app._start_live_segmentation()

    assert worker.start_calls == 1
    assert app.live_segmenter is worker
    assert recorder.block_callback == worker.submit_audio_block
    assert recorder.block_callback_error_handler == app._on_live_block_callback_error


def test_stop_live_segmentation_clears_recorder_callbacks_and_stops_worker():
    transcriber = FakeTranscriber()
    recorder = FakeRecorder(audio_data=None)
    stopped = []
    worker = SimpleNamespace(stop=lambda: stopped.append(True))

    app = make_app(segmenter=None, transcriber=transcriber)
    app.recorder = recorder
    app.live_segmenter = worker

    app._stop_live_segmentation()

    assert recorder.block_callback is None
    assert recorder.block_callback_error_handler is None
    assert stopped == [True]
    assert app.live_segmenter is None


def test_on_live_block_callback_error_marks_pipeline_degraded_once(overlay_calls):
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)

    app._on_live_block_callback_error(RuntimeError("queue submit failed"))
    app._on_live_block_callback_error(RuntimeError("later failure"))

    assert app._session.live_degraded_reason == "Live audio callback failed."
    assert overlay_calls == []


def test_recording_limit_handler_records_limit_and_uses_stop_flow():
    transcriber = FakeTranscriber()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.hotkey_manager = FakeHotkeyManager()
    stop_calls = []
    app._finish_recording_stop = lambda: stop_calls.append(True)

    app._handle_recording_limit_reached(300, session=app._session)

    assert app._session.limit_stop_seconds == 300
    assert app.hotkey_manager.processing_calls == 1
    assert stop_calls == [True]


def test_capture_error_reports_early_end_and_uses_stop_flow_once(capsys):
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.hotkey_manager = FakeHotkeyManager()
    app.tray = FakeTray()
    stop_calls = []
    app._finish_recording_stop = lambda: stop_calls.append(True)

    session = app._session
    app._on_capture_error("Microphone disconnected or stopped", session=session)
    app._on_capture_error("Microphone disconnected or stopped", session=session)

    assert stop_calls == [True]
    assert app.hotkey_manager.processing_calls == 1
    assert app.tray.statuses == ["Microphone error"]
    assert session.capture_error is True
    assert capsys.readouterr().out.count("finalizing captured audio") == 1


def test_late_capture_error_does_not_strand_hotkey_after_manual_stop():
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.hotkey_manager = FakeHotkeyManager()
    app.tray = FakeTray()
    stop_calls = []
    app._finish_recording_stop = lambda: stop_calls.append(True)

    session = app._session
    stop_current(app)
    app._on_capture_error("Microphone disconnected or stopped", session=session)

    assert stop_calls == [True]
    assert app.hotkey_manager.processing_calls == 0
    assert session.capture_error is False
    assert app.tray.statuses == []


@pytest.mark.parametrize(
    ("enabled", "playing", "pause_succeeded", "recording_failed", "expected_plays"),
    [
        (True, True, True, False, 1),
        (True, True, False, False, 0),
        (True, False, True, False, 0),
        (False, True, True, False, 0),
        (True, True, True, True, 0),
        (True, True, False, True, 0),
    ],
)
def test_media_resumes_only_after_successful_pause(
    monkeypatch, enabled, playing, pause_succeeded, recording_failed, expected_plays
):
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.config.pause_media_while_recording = enabled
    app._session.paused_media_source = "media.app"
    app.hotkey_manager = FakeHotkeyManager()
    app.tray = FakeTray()
    app.recorder = FakeRecorder(None)
    app.recorder.set_capture_error_callback = lambda callback: None
    plays = []
    pauses = []
    app.media_controller = SimpleNamespace(
        is_media_playing=lambda: playing,
        pause=lambda: pauses.append(True) or ("media.app" if pause_succeeded else None),
        play=lambda source_id: plays.append(source_id) or True,
    )

    def start_recording():
        if recording_failed:
            raise RuntimeError("microphone unavailable")

    app.recorder.start_recording = start_recording
    for name in (
        "_start_live_transcription",
        "_start_live_segmentation",
        "_stop_live_transcription",
        "_stop_live_segmentation",
    ):
        monkeypatch.setattr(app, name, lambda: None)
    app._on_recording_start(RecordingRequest())
    if not recording_failed:
        if app._media_pause_thread is not None:
            app._media_pause_thread.join(2)
            assert not app._media_pause_thread.is_alive()
        stop_current(app)
    assert len(pauses) == int(enabled and playing and not recording_failed)
    assert plays == ["media.app"] * expected_plays
    assert app._session.paused_media_source is None


def test_accepted_capture_error_cannot_stop_next_session(monkeypatch):
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.config.pause_media_while_recording = False
    app.hotkey_manager = FakeHotkeyManager()
    app.tray = FakeTray()
    app.recorder = FakeRecorder(None)
    callbacks = []
    app.recorder.set_capture_error_callback = callbacks.append
    app.recorder.start_recording = lambda: None
    for name in (
        "_start_live_transcription",
        "_start_live_segmentation",
        "_stop_live_transcription",
        "_stop_live_segmentation",
    ):
        monkeypatch.setattr(app, name, lambda: None)

    app._on_recording_start(RecordingRequest())
    accepted = threading.Event()
    release = threading.Event()
    old_callback = callbacks[-1]

    def delayed_error():
        accepted.set()
        release.wait(2)
        old_callback("old stream stopped")

    worker = threading.Thread(target=delayed_error)
    worker.start()
    try:
        assert accepted.wait(2)
        stop_current(app)
        app._on_recording_start(RecordingRequest())
    finally:
        release.set()
        worker.join(2)

    assert not worker.is_alive()
    assert app.recorder.stop_calls == 1
    assert app._session.stage is Stage.ACTIVE
    assert app.hotkey_manager.processing_calls == 0
    assert "Microphone error" not in app.tray.statuses
    # The current session's error still claims and completes its stop.
    callbacks[-1]("current stream stopped")
    assert app.recorder.stop_calls == 2
    assert app.hotkey_manager.processing_calls == 1


def make_startup_app(monkeypatch):
    """An app whose startup runs for real against fake capture and workers."""
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.config.pause_media_while_recording = False
    app.hotkey_manager = FakeHotkeyManager()
    app.tray = FakeTray()
    app.recorder = FakeRecorder(None)
    app.recorder.start_recording = lambda: None
    for name in (
        "_start_live_transcription",
        "_start_live_segmentation",
        "_stop_live_transcription",
        "_stop_live_segmentation",
    ):
        monkeypatch.setattr(app, name, lambda: None)
    return app


def test_duration_limit_finalizes_only_the_session_that_registered_it(monkeypatch):
    app = make_startup_app(monkeypatch)
    app.recorder.set_capture_error_callback = lambda callback: None
    handled = threading.Event()
    handle = app._handle_recording_limit_reached

    def handle_and_signal(duration_seconds, *, session):
        handle(duration_seconds, session=session)
        handled.set()

    monkeypatch.setattr(app, "_handle_recording_limit_reached", handle_and_signal)

    app._on_recording_start(RecordingRequest())
    first_session = app._session
    first_limit = app.recorder.recording_limit_callback
    first_limit(300)
    assert handled.wait(2)
    assert app.recorder.stop_calls == 1
    assert first_session.limit_stop_seconds == 300
    assert first_session.stage is Stage.DONE

    app._on_recording_start(RecordingRequest())
    second_session = app._session
    assert second_session.limit_stop_seconds is None
    handled.clear()
    first_limit(300)
    assert second_session.limit_stop_seconds is None
    app.recorder.recording_limit_callback(300)
    assert handled.wait(2)
    assert app.recorder.stop_calls == 2
    assert second_session.limit_stop_seconds == 300
    assert second_session.stage is Stage.DONE


def test_abandoned_startup_rejects_late_capture_error(monkeypatch):
    app = make_startup_app(monkeypatch)
    callbacks = []
    app.recorder.set_capture_error_callback = callbacks.append
    request = RecordingRequest()
    # A stop lands while the stream opens, so the capture commit fails.
    app.recorder.start_recording = request.request_stop

    app._on_recording_start(request)

    assert app._session.request is request
    assert app._session.stage is Stage.DONE
    assert not app._can_cancel()
    stops = app.recorder.stop_calls
    callbacks[-1]("stream stopped after abort")
    assert app.recorder.stop_calls == stops
    assert app.hotkey_manager.processing_calls == 0
    assert "Microphone error" not in app.tray.statuses


def test_mic_error_between_commit_and_cue_suppresses_recording_cue(
    monkeypatch, overlay_calls
):
    app = make_startup_app(monkeypatch)
    callbacks, errors = [], []
    app.recorder.set_capture_error_callback = callbacks.append
    claimed = threading.Event()
    app.hotkey_manager.set_processing = claimed.set
    request = RecordingRequest()
    commit = request.commit_capture

    def report_error():
        try:
            callbacks[-1]("Microphone disconnected or stopped")
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=report_error)

    def commit_then_fail():
        committed = commit()
        # The open stream fails after commit but before startup shows its cue.
        worker.start()
        assert claimed.wait(2)
        return committed

    request.commit_capture = commit_then_fail
    app._on_recording_start(request)
    worker.join(2)

    assert not worker.is_alive()
    assert errors == []
    assert "Recording..." not in app.tray.statuses
    assert main_module.RECORDING not in [
        call[0] for call in overlay_calls if isinstance(call, tuple)
    ]
    assert app.recorder.stop_calls == 1
    assert app._session.stage is Stage.DONE


def test_on_recording_start_leaves_recorder_reusable_after_failed_stream_start(
    monkeypatch,
    overlay_calls,
):
    fake_sd = SimpleNamespace(streams=[], fail_next_start=True)

    class FakeStream:
        def __init__(self, **kwargs):
            self.started = False
            self.closed = False
            fake_sd.streams.append(self)

        def start(self):
            if fake_sd.fail_next_start:
                fake_sd.fail_next_start = False
                raise OSError("device busy")
            self.started = True
            overlay_calls.append("stream-started")

        @property
        def active(self):
            return self.started and not self.closed

        def close(self):
            self.closed = True

    fake_sd.InputStream = FakeStream
    fake_sd.default = SimpleNamespace(device=(0, -1))
    fake_sd.query_hostapis = lambda: [{"name": "Windows WASAPI"}]
    fake_sd.query_devices = lambda: [
        {"name": "Default microphone", "hostapi": 0, "max_input_channels": 1}
    ]
    monkeypatch.setattr("src.audio.sd", fake_sd)

    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.config.pause_media_while_recording = False
    app.recorder = main_module.AudioRecorder(
        config=SimpleNamespace(get=lambda key, default=None: default)
    )
    app.tray = FakeTray()
    app.hotkey_manager = FakeHotkeyManager()
    live_calls = []
    monkeypatch.setattr(app, "_start_live_transcription", lambda: None)
    monkeypatch.setattr(app, "_start_live_segmentation", lambda: None)
    monkeypatch.setattr(
        app, "_stop_live_transcription", lambda: live_calls.append("transcription")
    )
    monkeypatch.setattr(
        app, "_stop_live_segmentation", lambda: live_calls.append("segmentation")
    )

    app._on_recording_start(RecordingRequest())

    [failed_stream] = fake_sd.streams
    assert failed_stream.closed is True
    assert app.recorder.is_recording() is False
    assert app.tray.statuses[-1] == "Error"
    assert app.hotkey_manager.idle_calls == 1
    assert live_calls == ["transcription", "segmentation"]
    # A failed start shows the capture error and never the recording pulse.
    assert overlay_calls == [("error", 1, "Couldn't start recording")]

    app._on_recording_start(RecordingRequest())

    retry_stream = fake_sd.streams[-1]
    assert retry_stream.started is True
    assert app.recorder.is_recording() is True
    assert app.tray.statuses[-1] == "Recording..."
    assert app.hotkey_manager.idle_calls == 1
    # The recording pulse is requested only after the input stream started.
    assert overlay_calls[1:] == ["stream-started", ("recording", 2, "")]


def test_on_recording_stop_finalizes_live_pipeline_and_resumes_media(
    monkeypatch, capsys
):
    transcriber = FakeTranscriber()
    audio_data = make_audio_data()
    app = make_app(segmenter=None, transcriber=transcriber)
    app.recorder = FakeRecorder(audio_data)
    app.tray = FakeTray()
    app.logger = FakeLogger()
    app.hotkey_manager = FakeHotkeyManager()
    app.media_controller = FakeMediaController()
    app._session.paused_media_source = "media.app"
    app.live_transcript_accumulator = main_module.TranscriptAccumulator()
    app.live_transcript_accumulator.add_chunk(
        SimpleNamespace(segment_id=0, text="tail kept", latency_seconds=0.1)
    )

    stop_order = []
    segmentation_stops = []
    transcription_stops = []
    copied_text = []
    play_media = app.media_controller.play
    monkeypatch.setattr(
        app.recorder,
        "stop_recording",
        lambda: stop_order.append("recorder") or audio_data,
    )
    monkeypatch.setattr(
        app.media_controller,
        "play",
        lambda source_id: stop_order.append("media") or play_media(source_id),
    )
    monkeypatch.setattr(
        app,
        "_stop_live_segmentation",
        lambda: stop_order.append("segmentation") or segmentation_stops.append(True),
    )
    monkeypatch.setattr(
        app,
        "_stop_live_transcription",
        lambda: stop_order.append("transcription") or transcription_stops.append(True),
    )
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copied_text.append(text) or True
    )
    perf_counter_values = iter([20.0, 20.5, 20.75, 20.75])
    monkeypatch.setattr(
        main_module.time, "perf_counter", lambda: next(perf_counter_values)
    )

    stop_current(app)

    assert app.tray.statuses[0] == "Finalizing..."
    # Media resumes on its own thread, so only capture closing first is ordered.
    assert stop_order[0] == "recorder"
    assert sorted(stop_order[1:]) == ["media", "segmentation", "transcription"]
    assert segmentation_stops == [True]
    assert transcription_stops == [True]
    assert copied_text == ["FINAL:tail kept"]
    [(logged_audio, logged_text)] = app.logger.entries
    assert logged_audio is audio_data
    assert logged_text == "FINAL:tail kept"
    stdout = capsys.readouterr().out
    assert "Live segments: count=1 avg_latency_s=0.10 max_latency_s=0.10" in stdout
    assert app.media_controller.play_calls == 1
    assert app.hotkey_manager.processing_calls == 1
    assert app.hotkey_manager.idle_calls == 1


def test_clipboard_copy_does_not_wait_for_media_resume(monkeypatch):
    app = make_stop_app(make_audio_data())
    app._session.paused_media_source = "media.app"
    app.live_transcript_accumulator = main_module.TranscriptAccumulator()
    app.live_transcript_accumulator.add_chunk(
        SimpleNamespace(segment_id=0, text="hello", latency_seconds=0.1)
    )
    copied, release_play = threading.Event(), threading.Event()
    plays = []

    def slow_play(source_id):
        # A stalled media call would deadlock here if Stop waited on it.
        assert release_play.wait(2)
        plays.append(source_id)
        return True

    def copy(text):
        copied.set()
        release_play.set()
        return True

    app.media_controller.play = slow_play
    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)

    stop_current(app)

    assert copied.is_set()
    # The session ends only after resume finishes, so it cannot race a new pause.
    assert plays == ["media.app"]
    assert app.tray.statuses[-1] == "Ready"


def test_recording_start_warms_ollama_once_while_warmup_runs():
    app = make_stop_app(None)
    app.config.ollama_enabled = True
    app.config.pause_media_while_recording = False
    app.recorder.set_capture_error_callback = lambda callback: None
    app.recorder.start_recording = lambda: None
    app._start_live_transcription = lambda: None
    app._start_live_segmentation = lambda: None
    started, release = threading.Event(), threading.Event()
    warmups = []

    def blocked_warmup():
        warmups.append(True)
        started.set()
        release.wait(2)

    app.transcriber.warm_llm_post_processor = blocked_warmup
    try:
        app._on_recording_start(RecordingRequest())
        assert started.wait(2)
        # A second start while the model is still loading reuses that warmup.
        assert app._start_ollama_warmup() is False
    finally:
        release.set()
    app._ollama_warmup_thread.join(2)

    assert warmups == [True]


def make_stop_app(audio_data):
    app = make_app(segmenter=None, transcriber=FakeTranscriber())
    app.recorder = FakeRecorder(audio_data)
    app.tray = FakeTray()
    app.logger = FakeLogger()
    app.hotkey_manager = FakeHotkeyManager()
    app.media_controller = FakeMediaController()
    app._last_session_id = 7
    app._session.id = 7
    app._stop_live_segmentation = lambda: None
    app._stop_live_transcription = lambda: None
    return app


@pytest.mark.parametrize(
    ("failure_stage", "error", "exit_code"),
    [
        (None, None, None),
        ("tray", KeyboardInterrupt(), None),
        ("tray", RuntimeError("tray failed"), 1),
        ("start", RuntimeError("startup failed"), 1),
        ("start", SystemExit(7), 7),
        ("construct", RuntimeError("construction failed"), 1),
    ],
    ids=[
        "normal-return",
        "tray-interrupt",
        "tray-error",
        "startup-error",
        "startup-exit",
        "construction-error",
    ],
)
@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_main_stops_constructed_app_on_exit(
    monkeypatch, failure_stage, error, exit_code, platform
):
    calls = []
    tray_threads = []
    monkeypatch.setattr(main_module.sys, "platform", platform)

    def start():
        calls.append("start")
        if failure_stage == "start":
            raise error

    def run_tray():
        calls.append("tray")
        tray_threads.append(threading.current_thread())
        if failure_stage == "tray":
            raise error

    app = SimpleNamespace(
        start=start,
        tray=SimpleNamespace(run=run_tray),
        stop=lambda: calls.append("stop"),
    )

    def construct_app(*, preload_model):
        assert preload_model is True
        calls.append("construct")
        if failure_stage == "construct":
            raise error
        return app

    monkeypatch.setattr(main_module, "MurmurApp", construct_app)

    if exit_code is None:
        main_module.main()
    else:
        with pytest.raises(SystemExit) as exc_info:
            main_module.main()
        assert exc_info.value.code == exit_code

    expected = ["construct"]
    if failure_stage != "construct":
        expected.append("start")
        if failure_stage != "start":
            expected.append("tray")
        expected.append("stop")
    assert calls == expected
    if tray_threads:
        assert (tray_threads[0] is threading.main_thread()) == (platform != "win32")
        if platform == "win32":
            assert not tray_threads[0].is_alive()


def test_windows_main_interrupt_stops_and_joins_blocked_tray(monkeypatch, capsys):
    monkeypatch.setattr(main_module.sys, "platform", "win32")
    released = threading.Event()
    tray_threads = []
    calls = []

    def run_tray():
        tray_threads.append(threading.current_thread())
        assert threading.current_thread() is not threading.main_thread()
        # Simulate a console interrupt while the tray cannot return by itself.
        _thread.interrupt_main()
        assert released.wait(5), "shutdown did not release the tray worker"
        calls.append("tray-finished")

    def stop():
        calls.append("stop")
        released.set()

    app = SimpleNamespace(
        start=lambda: None,
        tray=SimpleNamespace(run=run_tray),
        stop=stop,
    )
    monkeypatch.setattr(main_module, "MurmurApp", lambda **kwargs: app)

    main_module.main()

    assert calls == ["stop", "tray-finished"]
    assert not tray_threads[0].is_alive()
    assert "Interrupted by user." in capsys.readouterr().out


@pytest.mark.parametrize(
    ("entrypoint", "encoding"),
    [
        ("script", "cp1252"),
        ("script", "ascii"),
        ("script", None),
        ("console", "cp1252"),
        ("console", "ascii"),
        ("module", "cp1252"),
        ("module", "ascii"),
    ],
)
@pytest.mark.parametrize("outcome", ["copied", "no_audio", "start_failure"])
def test_entrypoints_record_with_restricted_output(
    monkeypatch, entrypoint, encoding, outcome
):
    """Exercise real start/stop and offline finalization without desktop hardware."""
    import run

    app = make_stop_app(None if outcome == "no_audio" else make_audio_data())
    app.segmenter = FakeSegmenter()
    app.config.pause_media_while_recording = True
    app.recorder.set_capture_error_callback = lambda callback: None
    starts = []
    copies = []

    def start_recording():
        starts.append(True)
        if outcome == "start_failure":
            raise RuntimeError("microphone unavailable")

    app.recorder.start_recording = start_recording
    # Exercise background media warning output and the offline VAD fallback.
    app.media_controller.is_media_playing = lambda: True
    app.media_controller.pause = lambda: None
    app._start_live_transcription = lambda: None
    app._start_live_segmentation = lambda: None

    def start_app():
        app._on_recording_start(RecordingRequest())
        if app._media_pause_thread is not None:
            app._media_pause_thread.join(2)
            assert not app._media_pause_thread.is_alive()

    app.start = start_app
    app.tray.run = (
        (lambda: stop_current(app)) if outcome != "start_failure" else lambda: None
    )
    app.stop = lambda: None
    monkeypatch.setattr(main_module, "MurmurApp", lambda **kwargs: app)
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copies.append(text) or True
    )
    monkeypatch.setattr(sys, "argv", ["run.py"])

    with (
        io.BytesIO() as output,
        io.TextIOWrapper(
            output, encoding=encoding or "ascii", errors="strict"
        ) as stream,
        monkeypatch.context() as streams,
    ):
        streams.setattr(sys, "stdout", stream if encoding else None)
        streams.setattr(sys, "stderr", stream if encoding else None)
        try:
            if entrypoint == "script":
                # run.py is also used by pythonw, the VBS launcher and packaging.
                runpy.run_path(run.__file__, run_name="__main__")
            elif entrypoint == "module":
                runpy.run_module("src", run_name="__main__")
            else:
                console = next(
                    entry
                    for entry in importlib.metadata.distribution("murmur").entry_points
                    if entry.name == "murmur" and entry.group == "console_scripts"
                )
                console.load()()
            if encoding:
                assert sys.stdout is stream
                stream.flush()
                messages = output.getvalue().decode(encoding)
                assert ("Recording started..." in messages) == (
                    outcome != "start_failure"
                )
                assert ("Warning: Failed to pause media playback" in messages) == (
                    outcome != "start_failure"
                )
                if outcome != "start_failure":
                    assert "Recording stopped." in messages
                if outcome == "copied":
                    assert "copied to clipboard." in messages
        finally:
            if encoding is None:
                sys.stdout.close()
                sys.stderr.close()

    assert starts == [True]
    assert app.recorder.stop_calls == int(outcome != "start_failure")
    assert copies == (["Fallback text."] if outcome == "copied" else [])
    assert app.hotkey_manager.idle_calls == 1
    assert app._session.stage is Stage.DONE


def test_stop_shows_processing_then_copied(monkeypatch, overlay_calls):
    app = make_stop_app(make_audio_data())
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda text: True)

    stop_current(app)

    assert overlay_calls == [("processing", 7, ""), ("success", 7, "")]


@pytest.mark.parametrize("live", [False, True])
def test_overflow_copy_shows_audio_lost_success_without_changing_text(
    monkeypatch, overlay_calls, capsys, live
):
    audio = make_audio_data()
    audio.input_overflowed = True
    app = make_stop_app(audio)
    if live:
        app.live_transcript_accumulator = main_module.TranscriptAccumulator()
        app.live_transcript_accumulator.add_chunk(
            SimpleNamespace(segment_id=0, text="private text", latency_seconds=0.1)
        )
    else:
        monkeypatch.setattr(
            app, "_transcribe_audio", lambda audio: FinalTranscript("private text")
        )
    copied = []
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copied.append(text) or True
    )

    stop_current(app)

    expected = "FINAL:private text" if live else "private text"
    assert copied == [expected]
    assert app.logger.entries[0][0] is audio
    assert app.logger.entries[0][1] == expected
    assert overlay_calls == [
        ("processing", 7, ""),
        ("success", 7, "Copied; some audio lost"),
    ]
    stdout = capsys.readouterr().out
    assert stdout.count("Warning: Microphone input overflow;") == 1
    assert "private text" not in stdout
    assert "private text" not in repr(overlay_calls)


@pytest.mark.parametrize("input_overflowed", [False, True])
@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("no_audio", "No audio captured"),
        ("no_speech", "No speech detected"),
        ("transcription_error", "Transcription failed"),
        ("clipboard_error", "Couldn't copy"),
    ],
)
def test_stop_failures_show_fixed_error_without_transcript(
    monkeypatch, overlay_calls, setup, message, input_overflowed
):
    audio = make_audio_data()
    audio.input_overflowed = input_overflowed
    app = make_stop_app(None if setup == "no_audio" else audio)
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda text: False)
    if setup == "no_speech":
        monkeypatch.setattr(
            app, "_transcribe_audio", lambda audio_data: FinalTranscript("")
        )
    elif setup == "transcription_error":

        def fail(audio_data):
            raise RuntimeError("private dictated text")

        monkeypatch.setattr(app, "_transcribe_audio", fail)

    stop_current(app)

    state = "recovery" if setup == "clipboard_error" else "error"
    assert overlay_calls[-1] == (state, 7, message)
    expected_processing = [] if setup == "no_audio" else [("processing", 7, "")]
    assert overlay_calls[:-1] == expected_processing
    assert "Fallback text" not in repr(overlay_calls)
    assert app.hotkey_manager.idle_calls == 1


def test_live_finalization_error_reports_before_returning_to_idle(
    monkeypatch, overlay_calls
):
    app = make_stop_app(make_audio_data())
    app.live_transcript_accumulator = main_module.TranscriptAccumulator()
    app.live_transcript_accumulator.add_chunk(
        SimpleNamespace(segment_id=0, text="live text", latency_seconds=0.1)
    )
    events = overlay_calls

    def fail_copy(text):
        raise RuntimeError("clipboard exploded")

    monkeypatch.setattr(main_module, "copy_to_clipboard", fail_copy)
    app.hotkey_manager.set_idle = lambda: events.append("idle")

    with pytest.raises(RuntimeError):
        stop_current(app)

    assert events[-2:] == [("error", 7, "Transcription failed"), "idle"]


def test_transient_clipboard_failure_recovers_once_without_prompt(
    monkeypatch, overlay_calls
):
    app = make_stop_app(make_audio_data())
    attempts = []

    def copy(text):
        attempts.append(text)
        return len(attempts) == 2

    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)
    stop_current(app)

    assert attempts == ["Fallback text."] * 2
    assert overlay_calls[-1] == ("success", 7, "")
    assert app._pending_copy is None
    assert len(app.logger.entries) == 1


def test_recovery_retries_only_failed_text_and_preserves_warning(
    monkeypatch, overlay_calls
):
    audio = make_audio_data()
    audio.input_overflowed = True
    app = make_stop_app(audio)
    attempts = []

    def copy(text):
        attempts.append(text)
        return len(attempts) == 4

    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)
    stop_current(app)
    assert len(attempts) == 2
    assert app._pending_copy.session_id == 7
    assert "Fallback text" not in repr(app._pending_copy)
    # Exercise a failed manual retry followed by a successful one.
    app._retry_copy(7)
    assert len(attempts) == 3
    assert overlay_calls[-1] == ("recovery", 7, "Retry failed")
    app._retry_copy(7)
    assert overlay_calls[-1] == ("success", 7, main_module.OVERLAY_AUDIO_INCOMPLETE)
    assert app._pending_copy is None
    app._retry_copy(7)
    assert attempts == ["Fallback text."] * 4
    assert len(app.logger.entries) == 1


@pytest.mark.parametrize("succeeds", [True, False])
def test_retry_ignores_extra_clicks_until_copy_finishes(
    monkeypatch, overlay_calls, succeeds
):
    app = make_stop_app(make_audio_data())
    app._offer_copy_retry(7, "temporary", "")
    started = threading.Event()
    release = threading.Event()
    done = threading.Event()
    copies = []

    def copy(text):
        copies.append(text)
        started.set()
        assert release.wait(2)
        return succeeds

    show = app._show_overlay

    def observe(state, message=""):
        show(state, message)
        done.set()

    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)
    monkeypatch.setattr(app, "_show_overlay", observe)
    app._on_recovery(7, True)
    try:
        assert started.wait(2)
        app._on_recovery(7, True)
        app._on_recovery(7, False)
        assert app._pending_copy.session_id == 7
        assert not done.is_set()
    finally:
        release.set()
    assert done.wait(2)
    assert copies == ["temporary"]
    if succeeds:
        assert overlay_calls[-1] == ("success", 7, "")
    else:
        assert overlay_calls[-1] == ("recovery", 7, "Retry failed")
        app._on_recovery(7, False)
        assert overlay_calls[-1] == ("hidden", 7, "")
    assert app._pending_copy is None


@pytest.mark.parametrize("copied", [True, False])
def test_expiry_during_manual_copy_waits_for_result(monkeypatch, overlay_calls, copied):
    app = make_stop_app(make_audio_data())
    monkeypatch.setattr(main_module, "COPY_RECOVERY_SECONDS", 0)
    monkeypatch.setattr(main_module, "COPY_WARNING_SECONDS", 0)
    started = threading.Event()
    expired = threading.Event()
    expire = app._expire_copy

    def expire_during_copy(session_id, cleared):
        assert started.wait(2)
        expire(session_id, cleared)
        expired.set()

    def copy(text):
        started.set()
        assert expired.wait(2)
        return copied

    monkeypatch.setattr(app, "_expire_copy", expire_during_copy)
    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)
    app._offer_copy_retry(7, "temporary", "")
    app._on_recovery(7, True)
    assert expired.wait(2)
    with app._lifecycle_lock:
        assert app._pending_copy is None
        assert overlay_calls[-2] == ("recovery", 7, "Expires soon")
        assert overlay_calls[-1] == ("success" if copied else "hidden", 7, "")


def test_pending_copy_discard_and_stale_actions(monkeypatch, overlay_calls):
    app = make_stop_app(make_audio_data())
    app._offer_copy_retry(7, "old", "")
    app._on_recovery(7, False)
    assert overlay_calls[-1] == ("hidden", 7, "")
    assert app._pending_copy is None
    app._last_session_id = 8
    app._offer_copy_retry(8, "new", "")
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: pytest.fail("stale copy")
    )
    app._on_recovery(7, False)
    app._retry_copy(7)
    assert app._pending_copy.session_id == 8
    app._on_recovery(8, False)


def test_failed_retry_during_warning_keeps_original_deadline(
    monkeypatch, overlay_calls
):
    app = make_stop_app(make_audio_data())
    pending = main_module._PendingCopy(7, "temporary", "")
    app._pending_copy = pending
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda _: False)
    waits = []

    def wait_for_timeout(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            app._retry_copy(7)
        return False

    monkeypatch.setattr(pending.cleared, "wait", wait_for_timeout)
    app._expire_copy(7, pending.cleared)

    assert waits == [10, 5]
    assert overlay_calls == [
        ("recovery", 7, "Expires soon"),
        ("recovery", 7, "Retry failed"),
        ("hidden", 7, ""),
    ]
    assert app._pending_copy is None


def test_recovery_warns_then_expires(monkeypatch, overlay_calls):
    app = make_stop_app(make_audio_data())
    monkeypatch.setattr(main_module, "COPY_RECOVERY_SECONDS", 0)
    monkeypatch.setattr(main_module, "COPY_WARNING_SECONDS", 0)
    expired = threading.Event()
    show = app._show_overlay

    def observe(state, message=""):
        show(state, message)
        if state == main_module.HIDDEN:
            expired.set()

    monkeypatch.setattr(app, "_show_overlay", observe)
    app._offer_copy_retry(7, "temporary", "")
    assert expired.wait(2)
    assert overlay_calls[-2:] == [("recovery", 7, "Expires soon"), ("hidden", 7, "")]
    assert app._pending_copy is None


def test_new_dictation_discards_pending_copy_before_delivery(
    monkeypatch, overlay_calls
):
    app = make_startup_app(monkeypatch)
    app.recorder.set_capture_error_callback = lambda callback: None
    app._offer_copy_retry(0, "previous", "")
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda _: pytest.fail("stale copy")
    )

    app._on_recording_start(RecordingRequest())
    assert app._pending_copy is None
    app._retry_copy(0)
    assert overlay_calls[-1] == ("recording", 1, "")


def test_overlay_failure_does_not_interrupt_dictation(monkeypatch, capsys):
    settings_gui = pytest.importorskip("src.settings_gui")

    def broken_overlay(*args, **kwargs):
        raise RuntimeError("overlay broke")

    monkeypatch.setattr(settings_gui, "request_overlay_state", broken_overlay)
    app = make_stop_app(make_audio_data())
    copied = []
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copied.append(text) or True
    )

    stop_current(app)

    assert copied == ["Fallback text."]
    assert app.hotkey_manager.idle_calls == 1
    assert "Recording overlay request failed." in capsys.readouterr().out


@pytest.mark.parametrize("input_overflowed", [False, True])
def test_cancel_capture_discards_session_and_resumes_media(
    monkeypatch, overlay_calls, input_overflowed
):
    audio = make_audio_data()
    audio.input_overflowed = input_overflowed
    app = make_stop_app(audio)
    app._session.paused_media_source = "media.app"
    copied = []
    monkeypatch.setattr(main_module, "copy_to_clipboard", copied.append)

    app._on_recording_cancel(7)
    app._on_recording_cancel(7)

    assert app.recorder.stop_calls == 1
    assert app.media_controller.play_calls == 1
    assert app.transcriber.audio_calls == []
    assert app.transcriber.finalize_calls == []
    assert copied == []
    assert app.logger.entries == []
    assert app.hotkey_manager.idle_calls == 1
    assert not app._can_cancel()
    assert overlay_calls == [("cancelled", 7, ""), ("cancelled_done", 7, "")]


def test_cancel_during_processing_waits_for_call_and_suppresses_delivery(
    monkeypatch, overlay_calls
):
    app = make_stop_app(make_audio_data())
    entered, release = threading.Event(), threading.Event()
    copied = []
    errors = []

    def transcribe(audio_data):
        entered.set()
        assert release.wait(2)
        return FinalTranscript("late result")

    def stop():
        try:
            stop_current(app)
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(app, "_transcribe_audio", transcribe)
    monkeypatch.setattr(main_module, "copy_to_clipboard", copied.append)
    thread = threading.Thread(target=stop)
    thread.start()
    try:
        assert entered.wait(2)
        app._on_recording_cancel(7)
        assert app.hotkey_manager.idle_calls == 0
        assert app._session.stage is Stage.STOPPING
        assert overlay_calls[-1] == ("cancelled", 7, "")
        # Still STOPPING, but the tray must not offer a second cancel.
        assert not app._can_cancel()
        app._on_recording_cancel(7)
        assert app.recorder.stop_calls == 1
    finally:
        release.set()
        thread.join(2)
    assert not thread.is_alive()
    assert not errors
    assert copied == []
    assert app.logger.entries == []
    assert app.live_transcript_accumulator is None
    assert app.hotkey_manager.idle_calls == 1
    assert overlay_calls[-1] == ("cancelled_done", 7, "")


def test_exit_cancels_normal_stop_while_final_transcription_is_blocked(
    monkeypatch, overlay_calls
):
    app = make_stop_app(make_audio_data())
    entered, release = threading.Event(), threading.Event()
    copied, errors = [], []
    app.hotkey_manager.unregister = lambda: None
    app.tray.stop = lambda: None
    app.recorder.is_recording = lambda: False
    closed = threading.Event()
    close_overlay = app._close_overlay

    def close():
        close_overlay()
        closed.set()

    monkeypatch.setattr(app, "_close_overlay", close)

    def transcribe(audio_data):
        entered.set()
        assert release.wait(2)
        return FinalTranscript("ignored after exit")

    def normal_stop():
        try:
            stop_current(app)
        except Exception as exc:
            errors.append(exc)

    def exit_app():
        try:
            app.stop()
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(app, "_transcribe_audio", transcribe)
    monkeypatch.setattr(main_module, "copy_to_clipboard", copied.append)
    stop_thread = threading.Thread(target=normal_stop)
    stop_thread.start()
    exit_thread = None
    try:
        assert entered.wait(2)
        exit_thread = threading.Thread(target=exit_app)
        exit_thread.start()
        assert app._shutdown_event.wait(2)
        assert closed.wait(2)
        assert stop_thread.is_alive()
        assert overlay_calls == [(main_module.PROCESSING, 7, ""), "close"]
        assert app._cancel_event.is_set()
        assert app.recorder.stop_calls == 1
    finally:
        release.set()
        stop_thread.join(2)
        if exit_thread is not None:
            exit_thread.join(2)

    assert not stop_thread.is_alive()
    assert exit_thread is None or not exit_thread.is_alive()
    assert errors == []
    assert copied == []
    assert app.logger.entries == []
    assert app.hotkey_manager.idle_calls == 0
    assert app._session.stage is Stage.DONE
    assert overlay_calls == [(main_module.PROCESSING, 7, ""), "close"]
    # Exit lost the stop claim to the normal stop, so it must not finalize again.
    assert app.recorder.stop_calls == 1


@pytest.mark.parametrize("play_result", [False, "raises"])
def test_exit_capture_discards_queued_workers_and_restores_media_once(
    monkeypatch, overlay_calls, play_result
):
    app = make_stop_app(make_audio_data())
    events = []
    queued_segments = [object()]
    app._session.paused_media_source = "media.app"
    app.hotkey_manager.unregister = lambda: None
    app.tray.stop = lambda: None
    app.recorder.stop_recording = lambda: (
        events.append("recorder.stop") or make_audio_data()
    )

    class QueuedWorker:
        def __init__(self, label):
            self.label = label

        def cancel(self):
            events.append(f"{self.label}.cancel")
            queued_segments.clear()

        def stop(self):
            assert not queued_segments
            events.append(f"{self.label}.stop")

        def is_degraded(self):
            return False

    app.live_segmenter = QueuedWorker("vad")
    app.live_transcription_worker = QueuedWorker("transcription")
    monkeypatch.setattr(
        app, "_stop_live_segmentation", MurmurApp._stop_live_segmentation.__get__(app)
    )
    monkeypatch.setattr(
        app, "_stop_live_transcription", MurmurApp._stop_live_transcription.__get__(app)
    )

    def play(source_id):
        events.append("media.play")
        if play_result == "raises":
            raise RuntimeError("media provider failed")
        return play_result

    app.media_controller.play = play
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: pytest.fail("copied")
    )

    app.stop()
    app.stop()

    assert events.count("media.play") == 1
    assert events.index("vad.cancel") < events.index("recorder.stop")
    assert events.index("transcription.cancel") < events.index("recorder.stop")
    assert events.index("recorder.stop") < events.index("media.play")
    assert events.index("media.play") < events.index("vad.stop")
    assert events.index("media.play") < events.index("transcription.stop")
    assert queued_segments == []
    assert app._session.paused_media_source is None
    assert app.transcriber.audio_calls == []
    assert app.transcriber.segment_calls == []
    assert app.logger.entries == []
    assert app.recorder.stop_calls == 0


def test_delivery_claim_prevents_cancel_before_copy_returns(monkeypatch, overlay_calls):
    app = make_stop_app(make_audio_data())
    entered, release = threading.Event(), threading.Event()
    copied = []
    errors = []

    def copy(text):
        entered.set()
        assert release.wait(2)
        copied.append(text)
        return True

    def stop():
        try:
            stop_current(app)
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)
    thread = threading.Thread(target=stop)
    thread.start()
    try:
        assert entered.wait(2)
        app._on_recording_cancel(7)
        assert not app._cancel_event.is_set()
        assert not app._can_cancel()
    finally:
        release.set()
        thread.join(2)
    assert not thread.is_alive()
    assert not errors
    assert copied == ["Fallback text."]
    assert len(app.logger.entries) == 1
    assert overlay_calls[-1] == ("success", 7, "")


def test_exit_after_delivery_claim_finishes_copy_and_log_without_late_ui(
    monkeypatch, overlay_calls
):
    app = make_stop_app(make_audio_data())
    entered, release = threading.Event(), threading.Event()
    copied, errors = [], []
    app.hotkey_manager.unregister = lambda: None
    app.tray.stop = lambda: None
    app.recorder.is_recording = lambda: False
    closed = threading.Event()
    close_overlay = app._close_overlay

    def close():
        close_overlay()
        closed.set()

    monkeypatch.setattr(app, "_close_overlay", close)

    def copy(text):
        entered.set()
        assert release.wait(2)
        copied.append(text)
        return True

    def stop():
        try:
            stop_current(app)
        except Exception as exc:
            errors.append(exc)

    def exit_app():
        try:
            app.stop()
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(main_module, "copy_to_clipboard", copy)
    stop_thread = threading.Thread(target=stop)
    stop_thread.start()
    exit_thread = None
    try:
        assert entered.wait(2)
        assert app._session.stage is Stage.DELIVERING
        exit_thread = threading.Thread(target=exit_app)
        exit_thread.start()
        assert app._shutdown_event.wait(2)
        assert closed.wait(2)
        assert stop_thread.is_alive()
        assert overlay_calls == [(main_module.PROCESSING, 7, ""), "close"]
        assert not app._cancel_event.is_set()
    finally:
        release.set()
        stop_thread.join(2)
        if exit_thread is not None:
            exit_thread.join(2)

    assert not stop_thread.is_alive()
    assert exit_thread is None or not exit_thread.is_alive()
    assert errors == []
    assert copied == ["Fallback text."]
    assert len(app.logger.entries) == 1
    assert overlay_calls == [(main_module.PROCESSING, 7, ""), "close"]


def test_stale_cancel_and_limit_do_not_claim_newer_session():
    app = make_stop_app(make_audio_data())
    # Still ACTIVE, so only the identity check can reject its callbacks.
    stale = Session(6, committed_request())
    app._on_recording_cancel(6)
    app._on_recording_limit_reached(60, session=stale)
    app._handle_recording_limit_reached(60, session=stale)
    app._on_capture_error("old stream stopped", session=stale)
    assert not app._cancel_event.is_set()
    assert app._session.stage is Stage.ACTIVE
    assert app.recorder.stop_calls == 0
    assert app._can_cancel()


@pytest.mark.parametrize("exit_app", [False, True])
def test_cancel_or_exit_while_normal_stop_drains_live_worker(
    monkeypatch, overlay_calls, exit_app
):
    app = make_stop_app(make_audio_data())
    entered, release = threading.Event(), threading.Event()
    errors = []
    monkeypatch.setattr(
        app, "_stop_live_transcription", MurmurApp._stop_live_transcription.__get__(app)
    )

    def transcribe(segment):
        entered.set()
        assert release.wait(2)
        return "discarded live text"

    monkeypatch.setattr(app.transcriber, "transcribe_segment", transcribe)
    app._start_live_transcription()
    worker = app.live_transcription_worker
    worker.submit_segment(SimpleNamespace(segment_id=0))
    if exit_app:
        app.hotkey_manager.unregister = lambda: None
        app.tray.stop = lambda: None
        app.recorder.is_recording = lambda: False

    def stop():
        try:
            stop_current(app)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=stop)
    thread.start()
    exit_thread = None
    try:
        assert entered.wait(2)
        if exit_app:
            exit_thread = threading.Thread(target=app.stop)
            exit_thread.start()
            assert app._shutdown_event.wait(2)
            assert app._cancel_event.is_set()
        else:
            app._on_recording_cancel(7)
        assert app.hotkey_manager.idle_calls == 0
        if not exit_app:
            assert overlay_calls[-1] == ("cancelled", 7, "")
    finally:
        release.set()
        thread.join(2)
        if exit_thread is not None:
            exit_thread.join(2)
        worker.stop()
    assert not thread.is_alive()
    assert exit_thread is None or not exit_thread.is_alive()
    assert not errors
    assert app.live_transcription_worker is None
    assert app.live_transcript_accumulator is None
    assert app.transcriber.audio_calls == []
    assert app.transcriber.finalize_calls == []
    assert app.logger.entries == []
    assert app.hotkey_manager.idle_calls == (0 if exit_app else 1)


@pytest.mark.parametrize("exit_app", [False, True])
def test_cancel_or_exit_during_stream_open_closes_without_commit(
    monkeypatch, overlay_calls, exit_app
):
    app = make_stop_app(make_audio_data())
    entered, release = threading.Event(), threading.Event()
    joining, finish_join = threading.Event(), threading.Event()
    errors = []
    app.config.pause_media_while_recording = True
    app.media_controller.is_media_playing = lambda: True
    app.media_controller.pause = lambda: "media.app"
    app.recorder.set_capture_error_callback = lambda callback: None
    app.hotkey_manager.unregister = lambda: None
    app.tray.stop = lambda: None
    monkeypatch.setattr(app, "_start_live_transcription", lambda: None)
    monkeypatch.setattr(app, "_start_live_segmentation", lambda: None)

    def wait_for_inference():
        # Playback must recover before an already-running call can delay teardown.
        assert app.media_controller.play_calls == 0
        joining.set()
        assert finish_join.wait(2)

    monkeypatch.setattr(app, "_stop_live_transcription", wait_for_inference)

    def start_stream():
        entered.set()
        assert release.wait(2)

    def start():
        try:
            app._on_recording_start(RecordingRequest())
        except Exception as exc:
            errors.append(exc)

    def cancel():
        try:
            if exit_app:
                app.stop()
            else:
                app._on_recording_cancel(app._session.id)
        except Exception as exc:
            errors.append(exc)

    def show(state, message=""):
        overlay_calls.append((state, app._session.id, message))

    monkeypatch.setattr(app.recorder, "start_recording", start_stream, raising=False)
    monkeypatch.setattr(app, "_show_overlay", show)
    starter = threading.Thread(target=start)
    canceller = threading.Thread(target=cancel)
    starter.start()
    try:
        assert entered.wait(2)
        canceller.start()
        assert app._cancel_event.wait(2)
        assert app.hotkey_manager.idle_calls == 0
        assert app.recorder.stop_calls == 0
        release.set()
        assert joining.wait(2)
        assert app.media_controller.play_calls == 0
        assert app.recorder.stop_calls == 1
    finally:
        release.set()
        finish_join.set()
        starter.join(2)
        if canceller.ident is not None:
            canceller.join(2)
    assert not starter.is_alive()
    assert not canceller.is_alive()
    assert not errors
    assert app.transcriber.audio_calls == []
    assert app.hotkey_manager.idle_calls == (0 if exit_app else 1)
    assert main_module.CANCELLED not in [call[0] for call in overlay_calls]
    assert main_module.CANCELLED_DONE not in [call[0] for call in overlay_calls]


@pytest.mark.parametrize("replaced", ["before_stop", "during_stop"])
@pytest.mark.parametrize("committed", [False, True])
def test_retired_hotkey_stop_does_not_cancel_or_finalize_next_attempt(
    monkeypatch, committed, replaced
):
    app = make_stop_app(make_audio_data())
    old, new = RecordingRequest(), RecordingRequest()
    if committed:
        assert old.commit_capture()
    old.request_stop()
    app._session = Session(7, old)
    app.hotkey_manager.request = old

    def replace_attempt():
        old.invalidate()
        app._session = Session(8, new)
        app.hotkey_manager.request = new

    if replaced == "before_stop":
        # The newer attempt already exists when the retired stop arrives.
        replace_attempt()
    elif committed:
        # The newer attempt lands between reading the session and claiming it.
        claim = app._claim_recording_stop

        def delayed_claim(session):
            replace_attempt()
            return claim(session)

        monkeypatch.setattr(app, "_claim_recording_stop", delayed_claim)
    else:
        cancel = app._on_recording_cancel

        def delayed_cancel(**kwargs):
            replace_attempt()
            return cancel(**kwargs)

        monkeypatch.setattr(app, "_on_recording_cancel", delayed_cancel)

    app._on_recording_stop(old, committed)

    assert app._session.request is new
    assert app._session.stage is Stage.ACTIVE
    assert not new.cancelled.is_set()
    assert app.recorder.stop_calls == 0
    assert app.hotkey_manager.idle_calls == 0
    assert app.media_controller.play_calls == 0


@pytest.mark.parametrize("exit_app", [False, True, "hotkey"])
@pytest.mark.parametrize("cancel_during_pause", [False, True])
def test_media_wait_cancel_or_exit_closes_capture_and_restores_late_pause(
    monkeypatch, overlay_calls, exit_app, cancel_during_pause
):
    app = make_stop_app(None)
    app.config.pause_media_while_recording = True
    request = RecordingRequest()
    entered, release, closed = (threading.Event(), threading.Event(), threading.Event())
    errors = []
    pauses, plays, opens = [], [], []

    def detect_playing():
        if not cancel_during_pause:
            entered.set()
            assert release.wait(2)
        return True

    def pause():
        if cancel_during_pause:
            entered.set()
            assert release.wait(2)
        pauses.append(True)
        return "media.app"

    app.media_controller.is_media_playing = detect_playing
    app.media_controller.pause = pause
    app.media_controller.play = lambda source_id: plays.append(True) or True
    app.recorder.start_recording = lambda: opens.append(True)
    original_stop = app.recorder.stop_recording

    def close_capture():
        result = original_stop()
        closed.set()
        return result

    app.recorder.stop_recording = close_capture
    app.hotkey_manager.request = request
    app.recorder.set_capture_error_callback = lambda callback: None
    app.recorder.set_recording_limit_callback = lambda callback: None
    app.hotkey_manager.stop_requests = lambda: (request.request_stop(), request)[1]
    app.hotkey_manager.unregister = lambda: None
    app.tray.stop = lambda: None
    monkeypatch.setattr(app, "_start_live_transcription", lambda: None)
    monkeypatch.setattr(app, "_start_live_segmentation", lambda: None)
    monkeypatch.setattr(app, "_stop_live_transcription", lambda: None)
    monkeypatch.setattr(app, "_stop_live_segmentation", lambda: None)

    def start():
        try:
            app._on_recording_start(request)
        except Exception as exc:
            errors.append(exc)

    starter = threading.Thread(target=start)

    def stop_session():
        if exit_app == "hotkey":
            assert request.request_stop()
            app._on_recording_stop(request, True)
        elif exit_app:
            app.stop()
        else:
            app._on_recording_cancel(app._session.id)

    action = threading.Thread(target=stop_session)
    starter.start()
    try:
        entered_startup = entered.wait(2)
        if not entered_startup:
            release.set()
            starter.join(2)
            assert errors == []
            pytest.fail("startup did not enter media detection")
        action.start()
        if exit_app != "hotkey":
            assert request.cancelled.wait(2)
        assert closed.wait(2)
        assert action.is_alive()
    finally:
        release.set()
        starter.join(2)
        if action.ident is not None:
            action.join(2)

    assert not starter.is_alive()
    assert not action.is_alive()
    assert errors == []
    assert opens == [True]
    assert pauses == ([True] if cancel_during_pause else [])
    assert plays == ([True] if cancel_during_pause else [])
    assert main_module.RECORDING in [
        call[0] for call in overlay_calls if isinstance(call, tuple)
    ]
    if not exit_app:
        assert main_module.CANCELLED in [
            call[0] for call in overlay_calls if isinstance(call, tuple)
        ]
    assert app.hotkey_manager.idle_calls == (0 if exit_app is True else 1)


def test_capture_and_cue_precede_workers_and_blocked_media(overlay_calls):
    app = make_stop_app(None)
    app.config.pause_media_while_recording = True
    request = RecordingRequest()
    app.hotkey_manager.request = request
    entered, release = threading.Event(), threading.Event()
    errors, events = [], []

    def detect_playing():
        events.append("media")
        entered.set()
        assert release.wait(2)
        return False

    def start():
        try:
            app._on_recording_start(request)
        except Exception as exc:
            errors.append(exc)

    app.media_controller.is_media_playing = detect_playing
    app.recorder.set_capture_error_callback = lambda callback: None

    def open_capture():
        assert not request.capture_committed
        events.append("capture")

    set_status = app.tray.set_status

    def cue(status):
        # The tray "Recording..." status is the user-visible recording cue.
        if status == "Recording...":
            assert request.capture_committed
            events.append("cue")
        set_status(status)

    app.recorder.start_recording = open_capture
    app.tray.set_status = cue
    app._start_live_transcription = lambda: events.append("transcription")
    app._start_live_segmentation = lambda: events.append("vad")
    starter = threading.Thread(target=start)
    starter.start()
    try:
        assert entered.wait(2)
        starter.join(2)
        assert not starter.is_alive()
        assert events == ["capture", "cue", "transcription", "vad", "media"]
        assert app.tray.statuses[-1] == "Recording..."
        assert request.request_stop()
    finally:
        release.set()
        starter.join(2)

    assert not starter.is_alive()
    assert not errors
    assert app._session.stage is Stage.ACTIVE
    app._on_recording_stop(request, True)

    assert app.tray.statuses[-1] == "Ready"
    assert app.hotkey_manager.idle_calls == 1
    assert app.recorder.stop_calls == 1
    assert main_module.RECORDING in [
        call[0] for call in overlay_calls if isinstance(call, tuple)
    ]


@pytest.mark.parametrize("failed_worker", ["transcription", "vad"])
def test_worker_setup_failure_keeps_capture_for_offline_processing(
    monkeypatch, overlay_calls, failed_worker
):
    audio = make_audio_data()
    app = make_stop_app(audio)
    app.config.pause_media_while_recording = False
    app.recorder.set_capture_error_callback = lambda callback: None
    app.recorder.start_recording = lambda: None
    app._start_live_transcription = lambda: None
    app._start_live_segmentation = lambda: None

    def fail_worker():
        raise RuntimeError("worker unavailable")

    name = (
        "_start_live_transcription"
        if failed_worker == "transcription"
        else "_start_live_segmentation"
    )
    monkeypatch.setattr(app, name, fail_worker)
    copies = []
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: copies.append(text) or True
    )
    request = RecordingRequest()
    app._on_recording_start(request)

    assert request.capture_committed
    assert app._session.stage is Stage.ACTIVE
    assert app.recorder.stop_calls == 0
    assert app._session.live_degraded_reason == "Live worker startup failed"
    assert overlay_calls == [(main_module.RECORDING, app._session.id, "")]
    stop_current(app)

    assert app.recorder.stop_calls == 1
    assert app.transcriber.audio_calls == [audio]
    assert copies == ["Fallback text."]


def test_failed_start_does_not_release_session_claimed_by_cancellation(monkeypatch):
    app = make_stop_app(None)
    app.config.pause_media_while_recording = False
    app.recorder.set_capture_error_callback = lambda callback: None
    armed = threading.Event()
    release_boundary = threading.Event()
    cancellation_claimed = threading.Event()
    release_cleanup = threading.Event()
    errors = []
    lock = threading.RLock()

    class ReleaseBoundaryLock:
        """Let cancellation claim the failed session before release takes its lock."""

        def __enter__(self):
            if threading.current_thread() is starter and armed.is_set():
                armed.clear()
                release_boundary.set()
                assert cancellation_claimed.wait(2)
            lock.acquire()
            return self

        def __exit__(self, *args):
            lock.release()

    def fail_start():
        armed.set()
        raise RuntimeError("microphone unavailable")

    finish_stop = app._finish_recording_stop

    def delayed_cleanup():
        cancellation_claimed.set()
        assert release_cleanup.wait(2)
        finish_stop()

    def start():
        try:
            app._on_recording_start(RecordingRequest())
        except Exception as exc:
            errors.append(exc)

    def cancel():
        try:
            assert release_boundary.wait(2)
            app._on_recording_cancel(app._session.id)
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(app, "_recording_stop_lock", ReleaseBoundaryLock())
    monkeypatch.setattr(app, "_start_live_transcription", lambda: None)
    monkeypatch.setattr(app, "_start_live_segmentation", lambda: None)
    monkeypatch.setattr(app.recorder, "start_recording", fail_start, raising=False)
    monkeypatch.setattr(app, "_finish_recording_stop", delayed_cleanup)
    starter = threading.Thread(target=start)
    canceller = threading.Thread(target=cancel)
    starter.start()
    canceller.start()
    try:
        assert cancellation_claimed.wait(2)
        starter.join(2)
        assert not starter.is_alive()
        assert app._cancel_event.is_set()
        assert app._session.stage is Stage.STOPPING
        assert app.hotkey_manager.idle_calls == 0
    finally:
        release_cleanup.set()
        starter.join(2)
        canceller.join(2)
    assert not canceller.is_alive()
    assert not errors
    assert app.hotkey_manager.idle_calls == 1
    assert app._session.stage is Stage.DONE
    assert app.recorder.stop_calls == 1


def test_exit_closes_microphone_before_waiting_for_session_teardown(monkeypatch):
    app = make_stop_app(None)
    app.hotkey_manager.unregister = lambda: None
    app.tray.stop = lambda: None
    waiting, release = threading.Event(), threading.Event()

    def wait_for_teardown():
        assert app.recorder.close_calls == 1
        waiting.set()
        assert release.wait(2)

    monkeypatch.setattr(app, "_finish_recording_stop", wait_for_teardown)
    shutdown = threading.Thread(target=app.stop)
    shutdown.start()
    try:
        assert waiting.wait(2)
        assert shutdown.is_alive()
        assert app.recorder.close_calls == 1
    finally:
        release.set()
        shutdown.join(2)
    assert not shutdown.is_alive()


def test_stop_app_closes_overlay(overlay_calls):
    app = make_stop_app(None)
    app._running = True
    app.hotkey_manager.unregister = lambda: None
    app.tray.stop = lambda: None
    app.recorder.is_recording = lambda: False
    app._offer_copy_retry(7, "temporary", "")

    app.stop()

    assert app._pending_copy is None
    assert overlay_calls[-1] == "close"
    assert app.recorder.close_calls == 1


@pytest.fixture
def usage_service(tmp_path):
    from src.usage_stats import UsageStatsService

    service = UsageStatsService(
        tmp_path / "statistics.sqlite3", enabled=True, provenance={}
    )
    service.summary().result(timeout=3)
    yield service
    assert service.close()


@pytest.mark.parametrize("copied", [False, True])
def test_statistics_clipboard_outcome_has_counts_without_text(
    usage_service, monkeypatch, copied
):
    app = make_app(None, FakeTranscriber())
    app._session.stats = usage_service.start_session()
    app.logger = FakeLogger(enabled=False)
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda _: copied)
    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("synthetic private marker"),
        finalization_started_at=main_module.time.perf_counter(),
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )
    rows = usage_service.export_rows().result(timeout=3)
    assert len(rows) == 1
    row = rows[0]
    assert row["outcome"] == ("success" if copied else "failed")
    assert row["final_word_count"] == 3
    assert (row["stop_to_clipboard_seconds"] is not None) is copied
    assert "synthetic private marker" not in str(rows)
    assert row["stage_clipboard_outcome"] == ("success" if copied else "failed")


def test_training_row_shares_statistics_session_id(usage_service, monkeypatch):
    app = make_app(None, FakeTranscriber())
    app._session.stats = usage_service.start_session()
    app.logger = FakeLogger()
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda _: True)
    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("Hello."),
        finalization_started_at=main_module.time.perf_counter(),
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )
    [row] = usage_service.export_rows().result(timeout=3)
    [cleanup] = app.logger.cleanup_details
    assert cleanup["session_id"] == row["session_id"]


@pytest.mark.parametrize("segmentation_error", [False, True])
def test_statistics_separates_normal_routing_from_error_fallback(
    usage_service, monkeypatch, segmentation_error
):
    segmenter = FakeSegmenter(
        error=RuntimeError("private raw exception") if segmentation_error else None
    )
    app = make_app(segmenter, FakeTranscriber())
    app._session.stats = usage_service.start_session()
    app.logger = FakeLogger(enabled=False)
    app.hotkey_manager = FakeHotkeyManager()
    monkeypatch.setattr(main_module, "copy_to_clipboard", lambda _: True)
    app._process_audio(
        make_audio_data(), finalization_started_at=main_module.time.perf_counter()
    )
    summary = usage_service.summary().result(timeout=3)
    assert summary["counts"]["success"] == 1
    assert summary["fallback_denominator"] == 1
    assert summary["fallback_count"] == int(segmentation_error)
    rows = usage_service.export_rows().result(timeout=3)
    assert "private raw exception" not in str(rows)
    assert rows[0]["transcription_route"] == "full_clip"


def test_statistics_files_unexpected_finalize_error_under_finalization(
    usage_service, monkeypatch
):
    app = make_app(None, FakeTranscriber())
    app.tray = FakeTray()
    app.hotkey_manager = FakeHotkeyManager()
    app._session.stats = usage_service.start_session()

    def fail_finalize():
        raise RuntimeError("cleanup bug")

    monkeypatch.setattr(app, "_stop_and_finalize_session", fail_finalize)
    with pytest.raises(RuntimeError):
        app._finish_recording_stop()
    row = usage_service.export_rows().result(timeout=3)[0]
    assert row["outcome"] == "failed"
    issues = json.loads(row["issues"])
    assert [(i["stage"], i["code"]) for i in issues] == [
        ("finalization", "unknown_error")
    ]


@pytest.mark.parametrize("capture_error", [False, True])
def test_statistics_capture_stage_fails_after_mid_recording_mic_error(
    usage_service, monkeypatch, capture_error
):
    app = make_app(None, FakeTranscriber())
    app.recorder = FakeRecorder(make_audio_data())
    app.tray = FakeTray()
    app.hotkey_manager = FakeHotkeyManager()
    app._session.stats = usage_service.start_session()
    for name in (
        "_show_overlay",
        "_resume_owned_media",
        "_stop_live_segmentation",
        "_stop_live_transcription",
        "_finalize_recording",
    ):
        monkeypatch.setattr(app, name, lambda *a, **k: None)
    if capture_error:
        app._on_capture_error("Microphone disconnected", session=app._session)
    else:
        stop_current(app)
    app._session.stats.finish("success")
    row = usage_service.export_rows().result(timeout=3)[0]
    assert row["stage_capture_outcome"] == ("failed" if capture_error else "success")


@pytest.mark.parametrize(
    ("observed", "expected"),
    [
        (None, {"whisper_failed": 1}),
        (("offline_whisper", "whisper_failed"), {"whisper_failed": 1}),
        (("local_cleanup", "local_cleanup_failed"), {"local_cleanup_failed": 1}),
    ],
)
def test_statistics_counts_one_transcription_failure_once(
    usage_service, monkeypatch, observed, expected
):
    from src.observations import emit_observation

    app = make_app(None, FakeTranscriber())
    app._session.stats = usage_service.start_session()
    app.hotkey_manager = FakeHotkeyManager()

    def fail_transcription(audio_data):
        if observed:
            stage, code = observed
            emit_observation(
                stage=None if stage == "offline_whisper" else stage,
                outcome="failed",
                seconds=0.1,
                code=code,
                category="error",
            )
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(app, "_transcribe_audio", fail_transcription)
    app._process_audio(make_audio_data(), finalization_started_at=10.0)
    summary = usage_service.summary().result(timeout=3)
    assert summary["counts"]["failed"] == 1
    assert summary["issues"] == expected


def test_statistics_disabled_cleanup_is_off_without_an_issue(usage_service):
    app = make_app(None, FakeTranscriber())
    collector = usage_service.start_session()
    app._session.stats = collector
    app._stats_observer()(
        {
            "stage": "llm_cleanup",
            "outcome": "off",
            "seconds": 0.0,
            "code": "cleanup_disabled",
            "category": "skip",
            "metadata": {"cleanup_model": None, "cleanup_enabled": False},
        }
    )
    collector.finish("success")
    summary = usage_service.summary().result(timeout=3)
    stage = summary["stages"]["ollama_cleanup"]
    assert (stage["off_count"], stage["skipped_count"]) == (1, 0)
    assert summary["issues"] == {}


def test_statistics_observer_classifies_recovered_cleanup_and_uses_fixed_collector(
    usage_service,
):
    app = make_app(None, FakeTranscriber())
    first = usage_service.start_session()
    app._session.stats = first
    observer = app._stats_observer()
    observer(
        {
            "stage": "llm_cleanup",
            "outcome": "failed",
            "seconds": 0.3,
            "code": "cleanup_timeout",
            "category": "timeout",
            "metadata": {"cleanup_model": "actual-model", "cleanup_enabled": True},
        }
    )
    first.finish("success")
    app._session.stats = usage_service.start_session()
    observer(
        {
            "stage": "whisper_live",
            "outcome": "success",
            "seconds": 9.0,
            "code": "whisper_completed",
            "category": "success",
            "metadata": {"whisper_model": "old-model", "device": "cpu"},
        }
    )
    summary = usage_service.summary().result(timeout=3)
    assert summary["recovered_failures"] == 1
    assert summary["stages"]["live_whisper"]["count"] == 0
    rows = usage_service.export_rows().result(timeout=3)
    completed = next(row for row in rows if row["outcome"] == "success")
    assert completed["cleanup_model"] == "actual-model"
    assert completed["stage_ollama_cleanup_failed_count"] == 1


def test_statistics_failure_does_not_prevent_clipboard_delivery(
    monkeypatch, overlay_calls
):
    class BrokenCollector:
        def stage(self, *args, **kwargs):
            raise OSError("synthetic private marker")

        issue = finish = stage

    app = make_app(None, FakeTranscriber())
    app._session.stats = BrokenCollector()
    app.logger = FakeLogger(enabled=False)
    deliveries = []
    monkeypatch.setattr(
        main_module, "copy_to_clipboard", lambda text: deliveries.append(text) or True
    )
    app._complete_transcription(
        make_audio_data(),
        FinalTranscript("delivered"),
        finalization_started_at=main_module.time.perf_counter(),
        live_segment_metrics=main_module.LiveSegmentMetrics.empty(),
    )
    assert deliveries == ["delivered"]
    assert overlay_calls == [(main_module.SUCCESS, 0, "")]


def make_update_app(monkeypatch, schedule_error=None):
    """Build an idle app with a downloaded release and record the restart path."""
    events = []
    app = MurmurApp.__new__(MurmurApp)
    app._shutdown_event = threading.Event()
    app.hotkey_manager = HotkeyManager()
    app.stop = lambda: events.append("stop")
    release = object()
    monkeypatch.setattr(main_module.updater, "pending_update", lambda: release)

    def schedule(info):
        events.append(("schedule", info is release))
        if schedule_error is not None:
            raise schedule_error

    monkeypatch.setattr(main_module.updater, "schedule_update", schedule)
    return app, events


def test_restart_to_update_refuses_during_a_session(monkeypatch):
    app, events = make_update_app(monkeypatch)
    app.hotkey_manager._on_hotkey_pressed()

    assert app._can_restart_to_update() is False
    assert app._restart_to_update() is False
    assert events == []


def test_restart_to_update_blocks_hotkey_then_shuts_down(monkeypatch):
    app, events = make_update_app(monkeypatch)

    assert app._can_restart_to_update() is True
    assert app._restart_to_update() is True
    assert events == [("schedule", True), "stop"]
    app.hotkey_manager._on_hotkey_pressed()
    assert app.hotkey_manager.get_state() is HotkeyState.IDLE


def test_failed_update_handoff_keeps_dictation_available(monkeypatch, capsys):
    app, events = make_update_app(monkeypatch, schedule_error=OSError("locked"))

    assert app._restart_to_update() is False
    assert events == [("schedule", True)]
    assert "locked" not in capsys.readouterr().out
    app.hotkey_manager._on_hotkey_pressed()
    assert app.hotkey_manager.get_state() is HotkeyState.RECORDING
