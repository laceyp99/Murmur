import queue
import tkinter as tk
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import settings_gui as settings_module
from src.config import DEFAULT_CONFIG, ConfigError, SettingRepair, StartupNotice


@pytest.mark.parametrize("cuda_build", [False, True])
def test_device_menu_and_tab_reset_match_torch_build(monkeypatch, cuda_build):
    import torch

    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: cuda_build)
    monkeypatch.setattr(settings_module.ctk, "CTkFrame", Mock())
    monkeypatch.setattr(settings_module.ctk, "CTkLabel", Mock())
    menu = Mock()
    monkeypatch.setattr(settings_module.ctk, "CTkOptionMenu", menu)
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.setting_vars = {}
    window.device_var = FakeValue("cuda")

    window._add_device_row(None, 1)

    options = menu.call_args.kwargs
    assert options["values"] == (["cuda", "cpu"] if cuda_build else ["cpu"])
    assert options["state"] == ("normal" if cuda_build else "disabled")
    assert options["variable"] is (window.device_var if cuda_build else None)
    assert window.device_var.get() == "cuda"

    window.device_var.set("cpu")
    window._reset_tab_to_defaults("Transcription")
    assert window.device_var.get() == ("cuda" if cuda_build else "cpu")


def test_overlay_cancel_dispatch_uses_latest_callback_and_session(monkeypatch):
    calls = []
    threads = []
    monkeypatch.setattr(settings_module, "_overlay_cancel_callback", None)
    monkeypatch.setattr(
        settings_module.threading,
        "Thread",
        lambda **kwargs: SimpleNamespace(start=lambda: threads.append(kwargs)),
    )
    settings_module._dispatch_overlay_cancel(1)
    assert threads == []
    settings_module.set_overlay_cancel_callback(
        lambda session: calls.append(("old", session))
    )
    settings_module.set_overlay_cancel_callback(
        lambda session: calls.append(("new", session))
    )
    settings_module._dispatch_overlay_cancel(7)
    assert calls == []
    assert threads[0]["daemon"] is True
    threads[0]["target"](*threads[0]["args"])
    assert calls == [("new", 7)]


def test_overlay_background_cancel_failure_omits_exception_contents(capsys):
    def fail(_session):
        raise ValueError("private transcript")

    settings_module._run_overlay_cancel(fail, 7)
    error = capsys.readouterr().out
    assert "ValueError" in error
    assert "private transcript" not in error


@pytest.mark.parametrize(
    ("work_size", "decorations", "scaling", "size", "minimum"),
    [
        ((1920, 1040), (16, 39), 1.0, (760, 700), (700, 640)),
        ((2560, 1400), (24, 59), 1.5, (760, 700), (700, 640)),
        ((1366, 728), (16, 39), 1.0, (760, 673), (700, 640)),
        ((1366, 708), (24, 59), 1.5, (760, 422), (700, 422)),
        ((1000, 708), (24, 59), 1.5, (640, 422), (640, 422)),
        ((1366, 728), (20, 49), 1.25, (760, 530), (700, 530)),
    ],
)
def test_settings_window_dimensions_fit_work_area(
    work_size, decorations, scaling, size, minimum
):
    actual_size, actual_minimum = settings_module._settings_window_dimensions(
        work_size, decorations, scaling
    )

    assert actual_size == size
    assert actual_minimum == minimum
    for dimension, border, available in zip(
        actual_size, decorations, work_size, strict=True
    ):
        assert dimension * scaling + border <= available - 16


class FakeValue:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class FakeConfig:
    def __init__(self):
        self.enable_logging = False
        self.start_with_windows = False
        self.set_calls = []
        self.startup_notice = None
        self.consume_calls = 0

    def set(self, key, value):
        self.set_calls.append((key, value))
        setattr(self, key, value)

    def update(self, values):
        for key, value in values.items():
            self.set(key, value)

    def get(self, key, default=None):
        return getattr(self, key, DEFAULT_CONFIG.get(key, default))

    def get_startup_notice(self):
        return self.startup_notice

    def consume_startup_notice(self):
        self.consume_calls += 1
        notice = self.startup_notice
        self.startup_notice = None
        return notice


@pytest.fixture
def autostart_window(monkeypatch):
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = FakeConfig()
    window.logger = FakeLogger()
    variables = {
        "hotkey": "hotkey",
        "model": "model",
        "device": "device",
        "lang": "language",
        "logging": "enable_logging",
        "diagnostic_logging": "diagnostic_logging",
        "diagnostic_debug": "diagnostic_debug",
        "pause_media": "pause_media_while_recording",
        "keep_microphone_ready": "keep_microphone_ready",
        "autostart": "start_with_windows",
        "ollama_enabled": "ollama_enabled",
        "ollama_endpoint": "ollama_endpoint",
        "ollama_model_name": "ollama_model_name",
        "ollama_preload_model": "ollama_preload_model",
    }
    for attr, key in variables.items():
        value = DEFAULT_CONFIG[key]
        setattr(window, attr + "_var", FakeValue(value if value is not None else ""))
    window.numeric_vars = make_numeric_vars()
    window.root = object()
    window._close = Mock()
    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(settings_module, "messagebox", Mock())
    monkeypatch.setattr(settings_module, "diagnostics", Mock())
    return window


@pytest.mark.parametrize(
    ("enabled", "debug"), [(True, False), (True, True), (False, True)]
)
def test_save_diagnostics_independently_of_training(
    autostart_window, monkeypatch, enabled, debug
):
    window = autostart_window
    monkeypatch.setattr(settings_module, "is_autostart_enabled", lambda: False)
    window.diagnostic_logging_var.set(enabled)
    window.diagnostic_debug_var.set(debug)

    window._save()

    assert window.config.diagnostic_logging is enabled
    assert window.config.diagnostic_debug is debug
    settings_module.diagnostics.configure.assert_called_once_with(
        enabled=enabled, debug=debug
    )
    settings_module.messagebox.askyesno.assert_not_called()
    assert window.config.enable_logging is False
    assert window.config.get("logging_consent_updated_at") is None


def test_debug_switch_tracks_logging_without_clearing_preference(monkeypatch):
    interpreter = tk.Tcl()
    logging_enabled = tk.BooleanVar(interpreter, value=False)
    debug = tk.BooleanVar(interpreter, value=True)
    switch = Mock()
    monkeypatch.setattr(settings_module.ctk, "CTkFrame", Mock())
    monkeypatch.setattr(settings_module.ctk, "CTkLabel", Mock())
    monkeypatch.setattr(settings_module.ctk, "CTkSwitch", Mock(return_value=switch))
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window._add_switch(
        None, 0, "Include debug details", debug, "Help", enabled_by=logging_enabled
    )

    assert switch.configure.call_args.kwargs["state"] == "disabled"
    logging_enabled.set(True)
    assert switch.configure.call_args.kwargs["state"] == "normal"
    logging_enabled.set(False)
    assert switch.configure.call_args.kwargs["state"] == "disabled"
    assert debug.get()


def test_open_training_folder_without_enabling_logging(
    autostart_window, monkeypatch, tmp_path
):
    folder = tmp_path / "training_data"
    monkeypatch.setattr(settings_module, "get_training_data_dir", lambda: folder)
    open_folder = Mock()
    monkeypatch.setattr(settings_module.os, "startfile", open_folder, raising=False)

    autostart_window._open_training_data_folder()

    assert folder.is_dir()
    open_folder.assert_called_once_with(folder)
    assert not autostart_window.config.enable_logging
    assert not autostart_window.logging_var.get()


def test_training_folder_creation_failure_reports_error(
    autostart_window, monkeypatch, tmp_path
):
    blocked = tmp_path / "training_data"
    blocked.touch()
    monkeypatch.setattr(settings_module, "get_training_data_dir", lambda: blocked)
    open_folder = Mock()
    monkeypatch.setattr(settings_module.os, "startfile", open_folder, raising=False)

    autostart_window._open_training_data_folder()

    open_folder.assert_not_called()
    assert (
        "training data folder" in settings_module.messagebox.showerror.call_args.args[1]
    )


def test_open_logs_folder_before_logging_is_enabled(
    autostart_window, monkeypatch, tmp_path
):
    folder = tmp_path / "logs"
    settings_module.diagnostics.log_directory.return_value = folder
    open_folder = Mock()
    monkeypatch.setattr(settings_module.os, "startfile", open_folder, raising=False)
    autostart_window._open_logs_folder()
    assert folder.is_dir()
    open_folder.assert_called_once_with(folder)
    settings_module.diagnostics.configure.assert_not_called()


def test_delete_diagnostics_requires_confirmation_and_reports_failure(autostart_window):
    messages = settings_module.messagebox
    delete = settings_module.diagnostics.delete_logs
    messages.askyesno.side_effect = [False, True]
    autostart_window._delete_diagnostic_logs()
    delete.assert_not_called()
    delete.side_effect = PermissionError()
    autostart_window._delete_diagnostic_logs()
    delete.assert_called_once_with()
    messages.showerror.assert_called_once()
    messages.showinfo.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_autostart_failure_does_not_save_or_close(
    autostart_window, monkeypatch, enabled
):
    window = autostart_window
    window.config.start_with_windows = not enabled
    window.autostart_var.set(enabled)
    monkeypatch.setattr(settings_module, "is_autostart_enabled", lambda: not enabled)
    apply = Mock(side_effect=PermissionError("access denied"))
    monkeypatch.setattr(settings_module, "set_autostart", apply)

    window._save()

    apply.assert_called_once_with(enabled)
    assert window.config.set_calls == []
    assert window.config.start_with_windows is not enabled
    assert window.autostart_var.get() is not enabled
    assert window.logger.enabled_calls == []
    window._close.assert_not_called()
    settings_module.messagebox.showinfo.assert_not_called()
    assert (
        "Could not update Start with Windows"
        in settings_module.messagebox.showerror.call_args.args[1]
    )


def test_save_retries_stale_disabled_registration(autostart_window, monkeypatch):
    window = autostart_window
    window.autostart_var.set(False)
    monkeypatch.setattr(settings_module, "is_autostart_enabled", lambda: True)
    apply = Mock()
    monkeypatch.setattr(settings_module, "set_autostart", apply)

    window._save()

    apply.assert_called_once_with(False)
    assert ("start_with_windows", False) in window.config.set_calls
    window._close.assert_called_once()


@pytest.mark.parametrize("config_fails", [False, True])
def test_disabled_autostart_save_needs_no_registry_write(
    autostart_window, monkeypatch, config_fails
):
    window = autostart_window
    window.autostart_var.set(False)
    window.hotkey_var.set("ctrl+alt+p")
    accesses = []

    def open_key(_root, _path, _reserved, access):
        accesses.append(access)
        if access == "write":
            raise PermissionError("Run key is read-only")
        return nullcontext(object())

    monkeypatch.setattr(
        "src.autostart.winreg",
        SimpleNamespace(
            HKEY_CURRENT_USER=object(),
            KEY_READ="read",
            KEY_SET_VALUE="write",
            OpenKey=open_key,
            QueryValueEx=Mock(side_effect=FileNotFoundError("no startup entry")),
        ),
    )
    if config_fails:
        window.config.update = Mock(side_effect=ConfigError("disk full"))

    window._save()

    assert accesses == ["read"]
    assert window.autostart_var.get() is False
    if config_fails:
        window._close.assert_not_called()
        message = settings_module.messagebox.showerror.call_args.args[1]
        assert "disk full" in message
        assert "could not be restored" not in message
    else:
        assert ("hotkey", "ctrl+alt+p") in window.config.set_calls
        assert ("start_with_windows", False) in window.config.set_calls
        settings_module.messagebox.showerror.assert_not_called()
        window._close.assert_called_once()


def test_autostart_read_failure_keeps_settings_open(autostart_window, monkeypatch):
    window = autostart_window
    monkeypatch.setattr(
        settings_module,
        "is_autostart_enabled",
        Mock(side_effect=PermissionError("access denied")),
    )
    apply = Mock()
    monkeypatch.setattr(settings_module, "set_autostart", apply)

    window._save()

    apply.assert_not_called()
    assert window.config.set_calls == []
    window._close.assert_not_called()
    assert (
        "Could not check Start with Windows"
        in settings_module.messagebox.showerror.call_args.args[1]
    )


@pytest.mark.parametrize("rollback_fails", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_config_failure_restores_autostart_or_reports_rollback_failure(
    autostart_window, monkeypatch, rollback_fails, enabled
):
    window = autostart_window
    window.config.start_with_windows = not enabled
    window.autostart_var.set(enabled)
    monkeypatch.setattr(settings_module, "is_autostart_enabled", lambda: not enabled)
    apply = Mock(
        side_effect=[None, PermissionError("access denied") if rollback_fails else None]
    )
    monkeypatch.setattr(settings_module, "set_autostart", apply)
    window.config.update = Mock(side_effect=ConfigError("disk full"))

    window._save()

    settings_module.diagnostics.configure.assert_not_called()
    assert [call.args for call in apply.call_args_list] == [(enabled,), (not enabled,)]
    assert window.config.start_with_windows is not enabled
    assert window.autostart_var.get() is (enabled if rollback_fails else not enabled)
    window._close.assert_not_called()
    settings_module.messagebox.showinfo.assert_not_called()
    message = settings_module.messagebox.showerror.call_args.args[1]
    assert "disk full" in message
    assert ("could not be restored" in message) is rollback_fails


def _banner_widgets(monkeypatch, notice):
    banner = Mock()
    label_factory = Mock()
    button_factory = Mock()
    monkeypatch.setattr(
        settings_module,
        "ctk",
        SimpleNamespace(
            CTkFrame=Mock(return_value=banner),
            CTkLabel=label_factory,
            CTkButton=button_factory,
            CTkFont=Mock(),
        ),
    )
    config = FakeConfig()
    config.startup_notice = notice
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.root = object()
    window.config = config
    window._startup_notice = config.get_startup_notice()
    window._add_startup_notice(row=1)
    labels = [call.kwargs.get("text") for call in label_factory.call_args_list]
    buttons = {
        call.kwargs["text"]: call.kwargs["command"]
        for call in button_factory.call_args_list
    }
    return window, config, banner, labels, buttons


def test_single_hotkey_reset_banner_is_one_row_without_details(monkeypatch):
    notice = StartupNotice(
        repairs=[SettingRepair("Hotkey", "ctrl+notakey", "ctrl+shift+space")]
    )

    _, _, _, labels, buttons = _banner_widgets(monkeypatch, notice)

    assert labels == [
        "⚠ Hotkey reset",
        "'ctrl+notakey' was invalid, now ctrl+shift+space",
    ]
    assert list(buttons) == ["Dismiss"]


def test_multi_repair_banner_offers_details_and_dismisses_without_saving(
    monkeypatch,
):
    notice = StartupNotice(
        repairs=[
            SettingRepair("Sample rate", "null", "16,000 Hz"),
            SettingRepair("Hotkey", "ctrl+notakey", "ctrl+shift+space"),
        ],
        backup_name="config.corrupt-1.json",
    )

    window, config, banner, labels, buttons = _banner_widgets(monkeypatch, notice)

    assert labels == ["⚠ 2 settings repaired", "Sample rate, Hotkey"]
    assert list(buttons) == ["Details", "Dismiss"]
    assert config.consume_calls == 0
    buttons["Dismiss"]()

    assert config.startup_notice is None
    assert config.consume_calls == 1
    assert config.set_calls == []
    banner.destroy.assert_called_once()
    assert window._startup_notice is None


def make_numeric_vars(**overrides):
    values = {
        "vad_aggressiveness": "1",
        "vad_padding_ms": "220",
        "vad_silence_duration_ms": "400",
        "max_recording_duration": "300",
        "ollama_timeout_seconds": "60",
    }
    values.update(overrides)
    return {key: FakeValue(value) for key, value in values.items()}


def test_microphone_refresh_keeps_unavailable_preference_and_shows_fallback(
    monkeypatch,
):
    from src.input_devices import InputDevice, InputSelection, InputStatus

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    preferred = {"name": "Focusrite", "hostapi": "WASAPI"}
    window.config = SimpleNamespace(microphone=preferred)
    window.microphone_var = FakeValue("")
    configured = []
    window.microphone_menu = SimpleNamespace(
        configure=lambda **kw: configured.append(kw)
    )
    window.microphone_status = SimpleNamespace(
        configure=lambda **kw: configured.append(kw)
    )
    fallback = InputDevice(2, "Laptop", "WASAPI")
    monkeypatch.setattr(settings_module, "list_input_devices", lambda: [fallback])
    monkeypatch.setattr(
        settings_module,
        "resolve_input_device",
        lambda preference: InputSelection(fallback, "preferred_missing"),
    )
    monkeypatch.setattr(
        settings_module.input_status, "get_status", lambda: InputStatus()
    )
    refreshes = []
    monkeypatch.setattr(
        settings_module.input_backend,
        "request_refresh",
        lambda: refreshes.append(True),
    )

    window._refresh_microphones(preferred, refresh_backend=True)

    assert refreshes == [True]
    assert window._selected_microphone() == preferred
    assert "Focusrite (WASAPI) (unavailable)" in configured[0]["values"]
    assert "Will use: Laptop (WASAPI) (fallback)" in configured[-1]["text"]


def test_unsaved_microphone_choice_is_labeled_pending(monkeypatch):
    from src.input_devices import InputDevice, InputSelection, InputStatus

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = SimpleNamespace(microphone=None)
    window.microphone_var = FakeValue("Focusrite (WASAPI)")
    window._microphone_choices = {
        "System default": None,
        "Focusrite (WASAPI)": {"name": "Focusrite", "hostapi": "WASAPI"},
    }
    configured = []
    window.microphone_status = SimpleNamespace(
        configure=lambda **kw: configured.append(kw)
    )
    default = InputDevice(0, "Laptop", "WASAPI")
    monkeypatch.setattr(
        settings_module,
        "resolve_input_device",
        lambda preference: InputSelection(default, "system_default"),
    )
    monkeypatch.setattr(
        settings_module.input_status, "get_status", lambda: InputStatus()
    )

    window._update_microphone_status()

    assert "Preferred" not in configured[-1]["text"]
    assert "Will use: Laptop (WASAPI)" in configured[-1]["text"]
    assert "Selected: Focusrite (WASAPI) (save to apply)" in configured[-1]["text"]


class FakeLogger:
    def __init__(self):
        self.enabled_calls = []
        self.summary = SimpleNamespace(file_count=0, total_bytes=0)
        self.purge_calls = 0

    def set_enabled(self, enabled):
        self.enabled_calls.append(enabled)

    def get_storage_summary(self):
        return self.summary

    def purge_all(self):
        self.purge_calls += 1
        return self.summary.file_count


def test_settings_ui_startup_failure_resets_thread_and_reports_error(
    monkeypatch, capsys
):
    requests = queue.Queue()
    requests.put("show")
    failures = []
    current_thread = settings_module.threading.current_thread()

    monkeypatch.setattr(settings_module, "_settings_requests", requests)
    monkeypatch.setattr(settings_module, "_settings_thread", current_thread)
    monkeypatch.setattr(
        settings_module, "_configure_windows_app_identity", lambda: None
    )
    monkeypatch.setattr(settings_module, "_configure_customtkinter", lambda: None)
    monkeypatch.setattr(
        settings_module.ctk,
        "CTk",
        lambda: (_ for _ in ()).throw(RuntimeError("Tk unavailable")),
    )
    monkeypatch.setattr(
        settings_module,
        "_settings_failure_callback",
        lambda: failures.append(True),
    )

    settings_module._run_settings_ui()

    assert settings_module._settings_thread is None
    assert requests.empty()
    assert failures == [True]
    output = capsys.readouterr().out
    assert "Failed to open settings. exception=RuntimeError" in output
    assert "Tk unavailable" not in output


def test_next_settings_click_discards_stale_requests_and_queues_one(monkeypatch):
    requests = queue.Queue()
    requests.put("show")
    thread_starts = []

    class FakeThread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def is_alive(self):
            return False

        def start(self):
            thread_starts.append(self)

    monkeypatch.setattr(settings_module, "_settings_requests", requests)
    monkeypatch.setattr(
        settings_module,
        "_settings_thread",
        SimpleNamespace(is_alive=lambda: False),
    )
    monkeypatch.setattr(settings_module.threading, "Thread", FakeThread)

    settings_module.show_settings()

    assert requests.qsize() == 1
    assert requests.get_nowait() == "show"
    assert len(thread_starts) == 1
    assert thread_starts[0].kwargs == {
        "target": settings_module._run_settings_ui,
        "args": (False,),
        "name": "MurmurSettingsUI",
        "daemon": True,
    }


def test_overlay_request_starts_ui_thread_and_queues_state(monkeypatch):
    requests = queue.Queue()
    thread_starts = []

    class FakeThread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def is_alive(self):
            return True

        def start(self):
            thread_starts.append(self)

    monkeypatch.setattr(settings_module, "_settings_requests", requests)
    monkeypatch.setattr(settings_module, "_settings_thread", None)
    monkeypatch.setattr(settings_module, "_overlay_unavailable", False)
    monkeypatch.setattr(settings_module.threading, "Thread", FakeThread)

    settings_module.request_overlay_state("recording", session=4)
    settings_module.request_overlay_state("processing", session=4)

    assert len(thread_starts) == 1
    # Background overlay starts hand focus back to the app being dictated into.
    assert thread_starts[0].kwargs["args"] == (True,)
    assert requests.get_nowait() == ("overlay", "recording", 4, "")
    assert requests.get_nowait() == ("overlay", "processing", 4, "")


def test_overlay_only_startup_failure_is_quiet_and_disables_overlay(
    monkeypatch, capsys
):
    requests = queue.Queue()
    requests.put(("overlay", "recording", 1, ""))
    failures = []

    monkeypatch.setattr(settings_module, "_settings_requests", requests)
    monkeypatch.setattr(
        settings_module, "_settings_thread", settings_module.threading.current_thread()
    )
    monkeypatch.setattr(settings_module, "_overlay_unavailable", False)
    monkeypatch.setattr(
        settings_module, "_configure_windows_app_identity", lambda: None
    )
    monkeypatch.setattr(settings_module, "_configure_customtkinter", lambda: None)
    monkeypatch.setattr(
        settings_module.ctk,
        "CTk",
        lambda: (_ for _ in ()).throw(RuntimeError("Tk unavailable")),
    )
    monkeypatch.setattr(
        settings_module,
        "_settings_failure_callback",
        lambda: failures.append(True),
    )

    settings_module._run_settings_ui()

    assert failures == []
    assert settings_module._overlay_unavailable is True
    assert requests.empty()
    output = capsys.readouterr().out
    assert "Recording overlay unavailable. exception=RuntimeError" in output
    assert "Failed to open settings" not in output

    started = []
    monkeypatch.setattr(
        settings_module,
        "_ensure_settings_ui_thread",
        lambda **kwargs: started.append(kwargs),
    )
    settings_module.request_overlay_state("processing", session=1)

    assert started == []
    assert requests.empty()


def test_overlay_startup_failure_before_request_is_quiet(monkeypatch, capsys):
    requests = queue.Queue()
    failures = []
    monkeypatch.setattr(settings_module, "_settings_requests", requests)
    monkeypatch.setattr(
        settings_module, "_settings_thread", settings_module.threading.current_thread()
    )
    monkeypatch.setattr(settings_module, "_overlay_unavailable", False)
    monkeypatch.setattr(
        settings_module, "_configure_windows_app_identity", lambda: None
    )
    monkeypatch.setattr(settings_module, "_configure_customtkinter", lambda: None)
    monkeypatch.setattr(
        settings_module.ctk,
        "CTk",
        lambda: (_ for _ in ()).throw(RuntimeError("Tk unavailable")),
    )
    monkeypatch.setattr(
        settings_module,
        "_settings_failure_callback",
        lambda: failures.append(True),
    )

    settings_module._run_settings_ui(return_focus=True)

    assert failures == []
    assert settings_module._overlay_unavailable is True
    assert (
        "Recording overlay unavailable. exception=RuntimeError"
        in capsys.readouterr().out
    )


def test_ui_requests_route_to_settings_and_overlay():
    calls = []
    service = SimpleNamespace(show=lambda: calls.append("settings"))
    overlay = SimpleNamespace(
        request=lambda *args: calls.append(("overlay", *args)),
        close=lambda: calls.append("close"),
    )

    settings_module._process_ui_request("show", service, overlay)
    settings_module._process_ui_request(
        ("overlay", "error", 2, "No speech detected"), service, overlay
    )
    settings_module._process_ui_request("overlay_close", service, overlay)

    assert calls == [
        "settings",
        ("overlay", "error", 2, "No speech detected"),
        "close",
    ]


class FakeUser32:
    """Plain functions, like ctypes ones, accept argtypes/restype attributes."""

    def __init__(self, live_windows):
        self.foreground_requests = []

        def is_window(hwnd):
            return hwnd in live_windows

        def set_foreground_window(hwnd):
            self.foreground_requests.append(hwnd)
            return True

        self.IsWindow = is_window
        self.SetForegroundWindow = set_foreground_window


@pytest.mark.parametrize(
    ("foreground", "live_windows", "expected"),
    [
        (0x100, {0x200}, [0x200]),  # hidden root took focus: hand it back
        (0x300, {0x200}, []),  # another Murmur window (e.g. Settings) keeps focus
        (0x200, {0x200}, []),  # focus never moved
        (0x100, set(), []),  # previous window closed meanwhile
    ],
)
def test_return_foreground_only_undoes_hidden_root_activation(
    monkeypatch, foreground, live_windows, expected
):
    user32 = FakeUser32(live_windows)
    monkeypatch.setattr(
        settings_module.ctypes, "windll", SimpleNamespace(user32=user32), raising=False
    )
    monkeypatch.setattr(settings_module, "_foreground_window", lambda: foreground)
    root = SimpleNamespace(wm_frame=lambda: "0x100")

    settings_module._return_foreground(0x200, root)

    assert user32.foreground_requests == expected


def test_close_overlay_does_not_start_ui_thread(monkeypatch):
    requests = queue.Queue()
    monkeypatch.setattr(settings_module, "_settings_requests", requests)
    monkeypatch.setattr(settings_module, "_settings_thread", None)

    settings_module.close_overlay()

    assert requests.empty()
    assert settings_module._settings_thread is None


def test_settings_window_service_focuses_existing_window_and_recreates_closed(
    monkeypatch,
):
    created_windows = []

    class FakeWindow:
        def __init__(self, master, on_close):
            self.master = master
            self.on_close = on_close
            self.open = True
            self.focus_calls = 0
            created_windows.append(self)

        def is_open(self):
            return self.open

        def focus(self):
            self.focus_calls += 1

        def close(self):
            self.open = False
            self.on_close(self)

    monkeypatch.setattr(settings_module, "SettingsWindow", FakeWindow)

    master = object()
    service = settings_module._SettingsWindowService(master)

    service.show()
    service.show()
    created_windows[0].close()
    service.show()

    assert len(created_windows) == 2
    assert created_windows[0].master is master
    assert created_windows[0].focus_calls == 2
    assert created_windows[1].focus_calls == 1


def test_apply_window_icon_reuses_loaded_resources_across_retries(monkeypatch):
    icon_path = "C:/fake/icon.ico"
    logo_path = "C:/fake/logo.png"
    after_callbacks = []
    iconbitmap_calls = []
    iconphoto_calls = []
    load_image_calls = []
    photoimage_calls = []

    class FakeCFunc:
        def __init__(self, func):
            self._func = func

        def __call__(self, *args, **kwargs):
            return self._func(*args, **kwargs)

    class FakeUser32:
        def __init__(self):
            self.GetParent = FakeCFunc(lambda hwnd: 0)
            self.LoadImageW = FakeCFunc(self._load_image)
            self.SendMessageW = FakeCFunc(lambda *args: 0)
            self.SetClassLongPtrW = FakeCFunc(lambda *args: 0)
            self.SetClassLongW = FakeCFunc(lambda *args: 0)

        def _load_image(self, _hinstance, _path, _image_type, width, height, _flags):
            load_image_calls.append((width, height))
            return 1000 + len(load_image_calls)

    class FakeWindow:
        def winfo_id(self):
            return 123

        def iconbitmap(self, default):
            iconbitmap_calls.append(default)

        def iconphoto(self, *_args):
            iconphoto_calls.append(_args)

        def after(self, _delay, callback):
            after_callbacks.append(callback)

    monkeypatch.setattr(settings_module, "get_app_icon_path", lambda: icon_path)
    monkeypatch.setattr(settings_module, "get_logo_path", lambda: logo_path)
    monkeypatch.setattr(
        settings_module.tk,
        "PhotoImage",
        lambda file: photoimage_calls.append(file) or SimpleNamespace(file=file),
    )
    monkeypatch.setattr(
        settings_module.ctypes,
        "windll",
        SimpleNamespace(user32=FakeUser32()),
        raising=False,
    )

    window = FakeWindow()
    result = settings_module._apply_window_icon(window)

    for callback in after_callbacks:
        callback()

    assert load_image_calls == [(16, 16), (32, 32)]
    assert photoimage_calls == [logo_path]
    assert len(iconbitmap_calls) == 5
    assert len(iconphoto_calls) == 5
    assert result["native"] == [1001, 1002]
    assert len(result["tk"]) == 1


def test_native_icon_class_handles_are_restored_when_photo_icon_fails(monkeypatch):
    class_calls = []

    class FakeCFunc:
        def __init__(self, func):
            self._func = func

        def __call__(self, *args):
            return self._func(*args)

    class FakeUser32:
        GetParent = FakeCFunc(lambda _hwnd: 0)
        GetClassLongPtrW = FakeCFunc(
            lambda _hwnd, index: (
                2001 if index == settings_module._GCLP_HICONSM else 2002
            )
        )
        LoadImageW = FakeCFunc(lambda *_args: 3001)
        SendMessageW = FakeCFunc(lambda *_args: 0)
        SetClassLongPtrW = FakeCFunc(
            lambda _hwnd, index, icon: class_calls.append((index, icon))
        )

    class FakeWindow:
        def winfo_id(self):
            return 123

        def iconbitmap(self, **_kwargs):
            return None

        def iconphoto(self, *_args):
            raise settings_module.tk.TclError("photo unavailable")

        def after(self, _delay, _callback):
            return None

    monkeypatch.setattr(settings_module, "get_app_icon_path", lambda: "icon.ico")
    monkeypatch.setattr(settings_module, "get_logo_path", lambda: "logo.png")
    monkeypatch.setattr(settings_module.tk, "PhotoImage", lambda **_kwargs: object())
    monkeypatch.setattr(
        settings_module.ctypes,
        "windll",
        SimpleNamespace(user32=FakeUser32()),
        raising=False,
    )

    result = settings_module._apply_window_icon(FakeWindow())

    assert result["class_before"] == [2001, 2002]
    assert class_calls[-2:] == [
        (settings_module._GCLP_HICONSM, 3001),
        (settings_module._GCLP_HICON, 3001),
    ]


def test_native_icon_partial_load_releases_created_handle(monkeypatch):
    destroyed_icons = []

    class FakeCFunc:
        def __init__(self, func):
            self._func = func

        def __call__(self, *args):
            return self._func(*args)

    class FakeUser32:
        def __init__(self):
            self.GetParent = FakeCFunc(lambda hwnd: 0)
            self.LoadImageW = FakeCFunc(self._load_image)
            self.DestroyIcon = FakeCFunc(lambda icon: destroyed_icons.append(icon))
            self._load_count = 0

        def _load_image(self, *_args):
            self._load_count += 1
            return 1001 if self._load_count == 1 else 0

    monkeypatch.setattr(
        settings_module.ctypes,
        "windll",
        SimpleNamespace(user32=FakeUser32()),
        raising=False,
    )
    window = SimpleNamespace(winfo_id=lambda: 123)

    assert settings_module._apply_native_window_icon(window, "C:/fake/icon.ico") is None
    assert destroyed_icons == [1001]


def test_close_destroys_window_before_releasing_native_icons(monkeypatch):
    calls = []
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window._closed = False
    window._window_icon = {"native": [1001, 1002], "class_before": [2001, 2002]}
    window._on_close = lambda closed_window: calls.append(("closed", closed_window))
    window.root = SimpleNamespace(destroy=lambda: calls.append(("destroyed", None)))
    monkeypatch.setattr(
        settings_module,
        "_destroy_native_icons",
        lambda icons: calls.append(("released", icons)),
    )
    monkeypatch.setattr(
        settings_module,
        "_restore_native_window_class_icons",
        lambda root, icons: calls.append(("restored", icons)),
    )

    window._close()

    assert calls == [
        ("restored", [2001, 2002]),
        ("destroyed", None),
        ("released", [1001, 1002]),
        ("closed", window),
    ]
    assert window._window_icon is None


def test_save_stamps_logging_consent_and_enables_logger(monkeypatch):
    config = FakeConfig()
    config.device = "cuda"
    logger = FakeLogger()
    set_autostart_calls = []
    info_calls = []

    monkeypatch.setattr(settings_module, "get_config", lambda: config)
    monkeypatch.setattr(settings_module, "get_logger", lambda: logger)
    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(
        settings_module,
        "set_autostart",
        lambda enabled: set_autostart_calls.append(enabled),
    )
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: info_calls.append((args, kwargs)),
            showerror=lambda *args, **kwargs: None,
        ),
    )
    monkeypatch.setattr(
        settings_module,
        "datetime",
        SimpleNamespace(
            now=lambda: SimpleNamespace(
                astimezone=lambda: SimpleNamespace(
                    isoformat=lambda: "2026-05-25T12:00:00-04:00"
                )
            )
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = logger
    window.hotkey_var = FakeValue("ctrl+alt+space")
    window.model_var = FakeValue("small")
    window.device_var = FakeValue("cpu")
    window.lang_var = FakeValue("")
    window.logging_var = FakeValue(True)
    window.diagnostic_logging_var = FakeValue(False)
    window.diagnostic_debug_var = FakeValue(False)
    window.pause_media_var = FakeValue(False)
    window.keep_microphone_ready_var = FakeValue(True)
    window.autostart_var = FakeValue(True)
    window.ollama_enabled_var = FakeValue(True)
    window.ollama_endpoint_var = FakeValue(" http://localhost:11434 ")
    window.ollama_model_name_var = FakeValue("granite4.1:3b")
    window.ollama_preload_model_var = FakeValue(False)
    window.numeric_vars = make_numeric_vars(
        vad_aggressiveness="99",
        ollama_timeout_seconds="3",
    )
    window.root = SimpleNamespace(destroy=lambda: None)

    window._save()

    assert config.set_calls == [
        ("hotkey", "ctrl+alt+space"),
        ("model", "small"),
        ("device", "cpu"),
        ("microphone", None),
        ("language", None),
        ("enable_logging", True),
        ("diagnostic_logging", False),
        ("diagnostic_debug", False),
        ("start_with_windows", True),
        ("pause_media_while_recording", False),
        ("keep_microphone_ready", True),
        ("ollama_enabled", True),
        ("ollama_endpoint", "http://localhost:11434"),
        ("ollama_model_name", "granite4.1:3b"),
        ("ollama_preload_model", False),
        ("vad_aggressiveness", 3),
        ("vad_padding_ms", 220),
        ("vad_silence_duration_ms", 400),
        ("max_recording_duration", 300),
        ("ollama_timeout_seconds", 5),
        ("logging_consent_updated_at", "2026-05-25T12:00:00-04:00"),
        ("logging_consent_source", "settings"),
    ]
    assert logger.enabled_calls == [True]
    assert set_autostart_calls == [True]
    assert len(info_calls) == 1
    assert "Device" in info_calls[0][0][1]
    assert "Keep microphone ready" in info_calls[0][0][1]
    assert info_calls[0][1] == {"parent": window.root}


@pytest.mark.parametrize("preferred", ["ctrl+alt+p", DEFAULT_CONFIG["hotkey"]])
def test_no_active_hotkey_lists_each_failed_shortcut_once(autostart_window, preferred):
    window = autostart_window
    window._hotkey_banner = Mock()
    window._hotkey_status = Mock()
    window._hotkey_detail = Mock()
    window._show_hotkey_status(preferred, None)

    text = window._hotkey_status.configure.call_args.kwargs["text"]
    window._hotkey_detail.grid_remove.assert_called_once()
    assert "Dictation unavailable" in text
    assert text.count(preferred) == text.count(DEFAULT_CONFIG["hotkey"]) == 1
    assert "Change Hotkey or click Save to retry" in text


@pytest.mark.parametrize(
    ("active", "result"),
    [(None, "failed"), (DEFAULT_CONFIG["hotkey"], "failed"), ("ctrl+u", "busy")],
)
def test_save_retries_preferred_and_keeps_other_changes_on_failure(
    autostart_window, monkeypatch, active, result
):
    window = autostart_window
    monkeypatch.setattr(settings_module, "is_autostart_enabled", lambda: False)
    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: False)
    manager = Mock(active_hotkey=active)
    notify = Mock()
    window._hotkeys = manager, notify
    window._hotkey_banner = Mock()
    window._hotkey_status = Mock()
    window._hotkey_detail = Mock()
    window.config.hotkey = "ctrl+alt+p"
    window.hotkey_var.set(window.config.hotkey)
    window.diagnostic_logging_var.set(True)
    manager.apply_hotkey.side_effect = lambda key, save: (
        result if save(False) else "unsaved"
    )

    window._save()

    assert manager.apply_hotkey.call_args.args[0] == window.config.hotkey
    assert "hotkey" not in dict(window.config.set_calls)
    assert window.config.diagnostic_logging
    settings_module.diagnostics.configure.assert_called_once_with(
        enabled=True, debug=False
    )
    window._close.assert_not_called()
    settings_module.messagebox.showinfo.assert_not_called()
    notify.assert_called_once_with()
    text = window._hotkey_status.configure.call_args.kwargs["text"]
    if result == "busy":
        assert "idle" in text
        assert "Could not register" not in text
    else:
        assert window.config.hotkey in text
    assert (f"Using {active}" if active else "Dictation unavailable") in text
    assert (
        "Other settings saved"
        in window._hotkey_detail.configure.call_args.kwargs["text"]
    )

    window.hotkey_var.set("ctrl+alt+y")
    manager.apply_hotkey.side_effect = lambda key, save: (
        "saved" if save(True) else "unsaved"
    )
    window._save()

    assert window.config.hotkey == "ctrl+alt+y"
    assert notify.call_count == 2
    assert "Restart" not in settings_module.messagebox.showinfo.call_args.args[1]
    window._close.assert_called_once_with()


def test_save_rejects_invalid_hotkey_without_persisting_changes(monkeypatch):
    config = FakeConfig()
    logger = FakeLogger()
    error_calls = []
    info_calls = []
    set_autostart_calls = []
    destroy_calls = []

    monkeypatch.setattr(settings_module, "get_config", lambda: config)
    monkeypatch.setattr(settings_module, "get_logger", lambda: logger)
    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: False)
    monkeypatch.setattr(
        settings_module,
        "set_autostart",
        lambda enabled: set_autostart_calls.append(enabled),
    )
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: info_calls.append((args, kwargs)),
            showerror=lambda *args, **kwargs: error_calls.append((args, kwargs)),
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = logger
    window.hotkey_var = FakeValue("not-a-real-key")
    window.model_var = FakeValue("small")
    window.device_var = FakeValue("cpu")
    window.lang_var = FakeValue("")
    window.logging_var = FakeValue(False)
    window.diagnostic_logging_var = FakeValue(False)
    window.diagnostic_debug_var = FakeValue(False)
    window.pause_media_var = FakeValue(True)
    window.keep_microphone_ready_var = FakeValue(False)
    window.autostart_var = FakeValue(False)
    window.ollama_enabled_var = FakeValue(True)
    window.ollama_endpoint_var = FakeValue("http://localhost:11434")
    window.ollama_model_name_var = FakeValue("granite4.1:3b")
    window.ollama_preload_model_var = FakeValue(True)
    window.numeric_vars = make_numeric_vars()
    window.root = SimpleNamespace(destroy=lambda: destroy_calls.append(True))

    window._save()

    assert config.set_calls == []
    assert logger.enabled_calls == []
    assert set_autostart_calls == []
    assert destroy_calls == []
    assert len(info_calls) == 0
    assert len(error_calls) == 1
    assert error_calls[0][1] == {"parent": window.root}


def test_save_rejects_non_numeric_setting_and_restores_persisted_value(monkeypatch):
    config = FakeConfig()
    config.max_recording_duration = 600
    logger = FakeLogger()
    error_calls = []
    destroy_calls = []

    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: None,
            showerror=lambda *args, **kwargs: error_calls.append((args, kwargs)),
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = logger
    window.hotkey_var = FakeValue("ctrl+alt+space")
    window.model_var = FakeValue("small")
    window.device_var = FakeValue("cpu")
    window.lang_var = FakeValue("")
    window.logging_var = FakeValue(False)
    window.diagnostic_logging_var = FakeValue(False)
    window.diagnostic_debug_var = FakeValue(False)
    window.pause_media_var = FakeValue(True)
    window.keep_microphone_ready_var = FakeValue(False)
    window.autostart_var = FakeValue(False)
    window.ollama_enabled_var = FakeValue(True)
    window.ollama_endpoint_var = FakeValue("http://localhost:11434")
    window.ollama_model_name_var = FakeValue("granite4.1:3b")
    window.ollama_preload_model_var = FakeValue(True)
    window.numeric_vars = make_numeric_vars(max_recording_duration="abc")
    window.root = SimpleNamespace(destroy=lambda: destroy_calls.append(True))

    window._save()

    assert config.set_calls == []
    assert logger.enabled_calls == []
    assert destroy_calls == []
    assert window.numeric_vars["max_recording_duration"].get() == "600"
    assert len(error_calls) == 1
    assert error_calls[0][1] == {"parent": window.root}


def test_invalid_form_does_not_ask_for_logging_consent(monkeypatch):
    config = FakeConfig()
    consent_prompts = []
    error_calls = []

    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: consent_prompts.append(args) or True,
            showinfo=lambda *args, **kwargs: None,
            showerror=lambda *args, **kwargs: error_calls.append(args),
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = FakeLogger()
    window.hotkey_var = FakeValue("ctrl+alt+space")
    window.lang_var = FakeValue("")
    window.logging_var = FakeValue(True)
    window.numeric_vars = make_numeric_vars(max_recording_duration="abc")
    window.root = SimpleNamespace(destroy=lambda: None)

    window._save()

    assert len(error_calls) == 1
    assert consent_prompts == []
    assert window.logging_var.get() is True
    assert config.set_calls == []


def test_save_rejects_non_finite_numeric_setting(monkeypatch):
    config = FakeConfig()
    config.max_recording_duration = 450
    logger = FakeLogger()
    error_calls = []
    destroy_calls = []

    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: None,
            showerror=lambda *args, **kwargs: error_calls.append((args, kwargs)),
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = logger
    window.hotkey_var = FakeValue("ctrl+alt+space")
    window.model_var = FakeValue("small")
    window.device_var = FakeValue("cpu")
    window.lang_var = FakeValue("")
    window.logging_var = FakeValue(False)
    window.diagnostic_logging_var = FakeValue(False)
    window.diagnostic_debug_var = FakeValue(False)
    window.pause_media_var = FakeValue(True)
    window.keep_microphone_ready_var = FakeValue(False)
    window.autostart_var = FakeValue(False)
    window.ollama_enabled_var = FakeValue(True)
    window.ollama_endpoint_var = FakeValue("http://localhost:11434")
    window.ollama_model_name_var = FakeValue("granite4.1:3b")
    window.ollama_preload_model_var = FakeValue(True)
    window.numeric_vars = make_numeric_vars(max_recording_duration="inf")
    window.root = SimpleNamespace(destroy=lambda: destroy_calls.append(True))

    window._save()

    assert config.set_calls == []
    assert logger.enabled_calls == []
    assert destroy_calls == []
    assert window.numeric_vars["max_recording_duration"].get() == "450"
    assert len(error_calls) == 1
    assert error_calls[0][1] == {"parent": window.root}


@pytest.mark.parametrize(
    ("endpoint", "model_name"),
    [
        ("", "granite4.1:3b"),
        ("http://localhost:11434", ""),
    ],
)
def test_save_rejects_blank_ollama_settings_when_cleanup_enabled(
    monkeypatch, endpoint, model_name
):
    config = FakeConfig()
    logger = FakeLogger()
    error_calls = []
    destroy_calls = []

    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: None,
            showerror=lambda *args, **kwargs: error_calls.append((args, kwargs)),
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = logger
    window.hotkey_var = FakeValue("ctrl+alt+space")
    window.model_var = FakeValue("small")
    window.device_var = FakeValue("cpu")
    window.lang_var = FakeValue("")
    window.logging_var = FakeValue(False)
    window.diagnostic_logging_var = FakeValue(False)
    window.diagnostic_debug_var = FakeValue(False)
    window.pause_media_var = FakeValue(True)
    window.keep_microphone_ready_var = FakeValue(False)
    window.autostart_var = FakeValue(False)
    window.ollama_enabled_var = FakeValue(True)
    window.ollama_endpoint_var = FakeValue(endpoint)
    window.ollama_model_name_var = FakeValue(model_name)
    window.ollama_preload_model_var = FakeValue(True)
    window.numeric_vars = make_numeric_vars()
    window.root = SimpleNamespace(destroy=lambda: destroy_calls.append(True))

    window._save()

    assert config.set_calls == []
    assert logger.enabled_calls == []
    assert destroy_calls == []
    assert len(error_calls) == 1
    assert "Ollama endpoint and model" in error_calls[0][0][1]
    assert error_calls[0][1] == {"parent": window.root}


def test_changed_restart_settings_warns_when_save_clamps_existing_config():
    config = FakeConfig()
    config.max_recording_duration = 5000
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config

    changed_settings = window._changed_restart_settings(
        {"max_recording_duration": 1800}
    )

    assert changed_settings == ["Maximum recording duration"]


def test_changed_restart_settings_warns_when_existing_numeric_config_is_invalid():
    config = FakeConfig()
    config.vad_aggressiveness = "not-a-number"
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config

    changed_settings = window._changed_restart_settings({"vad_aggressiveness": 1})

    assert changed_settings == ["VAD aggressiveness"]


def test_changed_restart_settings_warns_when_save_repairs_invalid_select():
    config = FakeConfig()
    config.model = "bogus"
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config

    changed_settings = window._changed_restart_settings({"model": "base"})

    assert changed_settings == ["Whisper model"]


def test_save_rejects_invalid_whisper_language(monkeypatch):
    config = FakeConfig()
    logger = FakeLogger()
    error_calls = []
    destroy_calls = []

    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: None,
            showerror=lambda *args, **kwargs: error_calls.append((args, kwargs)),
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = logger
    window.hotkey_var = FakeValue("ctrl+alt+space")
    window.lang_var = FakeValue("englsh")
    window.root = SimpleNamespace(destroy=lambda: destroy_calls.append(True))

    window._save()

    assert config.set_calls == []
    assert logger.enabled_calls == []
    assert destroy_calls == []
    assert len(error_calls) == 1
    assert "Whisper language code or name" in error_calls[0][0][1]
    assert error_calls[0][1] == {"parent": window.root}


@pytest.mark.parametrize("language", ["en", "English", "", "none"])
def test_save_accepts_supported_or_auto_detect_language(monkeypatch, language):
    config = FakeConfig()
    logger = FakeLogger()
    error_calls = []

    monkeypatch.setattr(settings_module, "is_hotkey_valid", lambda value: True)
    monkeypatch.setattr(settings_module, "set_autostart", lambda enabled: None)
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: None,
            showerror=lambda *args, **kwargs: error_calls.append((args, kwargs)),
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = config
    window.logger = logger
    window.hotkey_var = FakeValue("ctrl+alt+space")
    window.model_var = FakeValue("small")
    window.device_var = FakeValue("cpu")
    window.lang_var = FakeValue(language)
    window.logging_var = FakeValue(False)
    window.diagnostic_logging_var = FakeValue(False)
    window.diagnostic_debug_var = FakeValue(False)
    window.pause_media_var = FakeValue(True)
    window.keep_microphone_ready_var = FakeValue(False)
    window.autostart_var = FakeValue(False)
    window.ollama_enabled_var = FakeValue(False)
    window.ollama_endpoint_var = FakeValue("")
    window.ollama_model_name_var = FakeValue("")
    window.ollama_preload_model_var = FakeValue(False)
    window.numeric_vars = make_numeric_vars()
    window.root = SimpleNamespace(destroy=lambda: None)

    window._save()

    assert error_calls == []
    expected_language = language if language not in {"", "none"} else None
    assert ("language", expected_language) in config.set_calls


def test_slider_number_of_steps_uses_numeric_setting_step():
    vad_padding = settings_module.SETTINGS_BY_KEY["vad_padding_ms"]

    assert settings_module._slider_number_of_steps(vad_padding) == 75


def test_reset_tab_to_defaults_preserves_other_tab_edits():
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    hotkey_var = FakeValue("ctrl+alt+p")
    vad_var = FakeValue("800")
    model_var = FakeValue("large")
    window.setting_vars = {
        "hotkey": hotkey_var,
        "vad_padding_ms": vad_var,
        "model": model_var,
    }

    window._reset_tab_to_defaults("VAD")

    assert hotkey_var.get() == "ctrl+alt+p"
    assert vad_var.get() == "220"
    assert model_var.get() == "large"

    window.keep_microphone_ready_var = FakeValue(True)
    window.setting_vars["keep_microphone_ready"] = window.keep_microphone_ready_var
    window._refresh_microphones = lambda preference: None
    window._reset_tab_to_defaults("General")

    assert window.keep_microphone_ready_var.get() is False
    assert vad_var.get() == "220"
    assert model_var.get() == "large"


def test_ollama_connection_test_uses_unsaved_values(monkeypatch):
    checks = []
    info_calls = []
    after_callbacks = []
    thread_starts = []

    class FakeButton:
        def __init__(self):
            self.configure_calls = []

        def configure(self, **kwargs):
            self.configure_calls.append(kwargs)

    class FakeRoot:
        def after(self, _delay, callback):
            after_callbacks.append(callback)

    class FakeThread:
        def __init__(self, target, daemon):
            self.target = target
            self.daemon = daemon

        def start(self):
            thread_starts.append(self)

    monkeypatch.setattr(
        settings_module,
        "threading",
        SimpleNamespace(
            Thread=FakeThread,
            current_thread=settings_module.threading.current_thread,
        ),
    )
    monkeypatch.setattr(
        settings_module,
        "_ollama_connection_test_results",
        queue.Queue(),
    )
    monkeypatch.setattr(
        settings_module,
        "check_ollama_connection",
        lambda **kwargs: (
            checks.append(kwargs) or SimpleNamespace(ok=True, message="connected")
        ),
    )
    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: True,
            showinfo=lambda *args, **kwargs: info_calls.append((args, kwargs)),
            showerror=lambda *args, **kwargs: None,
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.root = FakeRoot()
    window._ollama_test_button = FakeButton()
    window.ollama_endpoint_var = FakeValue("http://127.0.0.1:11434")
    window.ollama_model_name_var = FakeValue("qwen:latest")
    window.numeric_vars = make_numeric_vars(ollama_timeout_seconds="300")

    window._test_ollama_connection()

    assert len(thread_starts) == 1
    assert checks == []
    assert window._ollama_test_button.configure_calls[0] == {
        "state": "disabled",
        "text": "Testing…",
    }

    thread_starts[0].target()

    assert checks == [
        {
            "endpoint": "http://127.0.0.1:11434",
            "model_name": "qwen:latest",
            "timeout": 300,
        }
    ]
    assert len(after_callbacks) == 1
    assert info_calls == []

    after_callbacks[0]()

    assert len(info_calls) == 1
    assert info_calls[0][1] == {"parent": window.root}
    assert window._ollama_test_button.configure_calls[-1] == {
        "state": "normal",
        "text": "Test Ollama Connection",
    }


def test_purge_training_data_confirms_count_and_size(monkeypatch):
    logger = FakeLogger()
    logger.summary = SimpleNamespace(file_count=2, total_bytes=1536)
    confirm_calls = []
    info_calls = []

    monkeypatch.setattr(
        settings_module,
        "messagebox",
        SimpleNamespace(
            askyesno=lambda *args, **kwargs: (
                confirm_calls.append((args, kwargs)) or True
            ),
            showinfo=lambda *args, **kwargs: info_calls.append((args, kwargs)),
            showerror=lambda *args, **kwargs: None,
        ),
    )

    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.logger = logger
    window.root = object()

    window._purge_training_data()

    assert logger.purge_calls == 1
    assert "Files: 2" in confirm_calls[0][0][1]
    assert "Approximate size: 1.5 KB" in confirm_calls[0][0][1]
    assert confirm_calls[0][1] == {"parent": window.root}
    assert len(info_calls) == 1
    assert info_calls[0][1] == {"parent": window.root}


@pytest.mark.parametrize(
    ("state", "enabled", "status", "polls"),
    [
        (
            settings_module.updater.UpdateState.UNAVAILABLE,
            "disabled",
            "Updates require the installed version",
            0,
        ),
        (settings_module.updater.UpdateState.CHECKING, "disabled", None, 1),
        (settings_module.updater.UpdateState.FAILED, "normal", None, 0),
    ],
)
def test_update_controls_mirror_updater_state(
    monkeypatch, state, enabled, status, polls
):
    class FakeWidget:
        def __init__(self):
            self.options = {}

        def configure(self, **kwargs):
            self.options.update(kwargs)

    after_calls = []
    monkeypatch.setattr(settings_module.updater, "get_state", lambda: state)
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.root = SimpleNamespace(after=lambda *args: after_calls.append(args))
    window._update_button = FakeWidget()
    window._update_status_label = FakeWidget()

    window._render_update_state()

    assert window._update_button.options == {"state": enabled}
    if status is not None:
        assert window._update_status_label.options == {"text": status}
    assert len(after_calls) == polls


class FakeMicrophoneTest:
    def __init__(self, selection):
        self.selection = selection
        self.started = []
        self.stops = 0
        self.reading = None
        self.capturing = False

    def start(self, preference):
        self.started.append(preference)
        return self.selection

    def stop(self, *, resume=True):
        self.stops += 1

    def poll(self):
        return self.reading

    def capture_active(self):
        return self.capturing


def make_microphone_test_window(test):
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window.config = SimpleNamespace(microphone=None)
    window._closed = False
    window._microphone_test = test
    window._microphone_test_running = False
    window._meter_ballistics = settings_module.MeterBallistics()
    window._meter_capturing = False
    window._microphone_choices = {
        "System default": None,
        "Headset (WASAPI)": {"name": "Headset", "hostapi": "WASAPI"},
    }
    window.microphone_var = FakeValue("Headset (WASAPI)")
    window.microphone_test_button = Mock()
    window.microphone_test_status = Mock()
    window.root = Mock()
    window._update_microphone_status = lambda: None
    window._draw_microphone_meter = Mock()
    return window


def test_microphone_test_names_fallback_and_restarts_on_device_change():
    from src.input_devices import InputDevice, InputSelection

    laptop = InputDevice(0, "Laptop", "WASAPI")
    test = FakeMicrophoneTest(InputSelection(laptop, "preferred_open_failed"))
    window = make_microphone_test_window(test)

    window._toggle_microphone_test()

    window.microphone_test_button.configure.assert_called_with(text="Stop test")
    window.microphone_test_status.configure.assert_called_with(
        text="Testing: Laptop (WASAPI), fallback. Couldn't use Headset."
    )
    window.microphone_var.set("System default")
    window._on_microphone_selected()
    assert test.started == [{"name": "Headset", "hostapi": "WASAPI"}, None]

    window._toggle_microphone_test()
    assert test.stops == 1
    assert not window._microphone_test_running


def test_microphone_test_reports_disconnect_and_greys_out_during_capture():
    from src.input_devices import InputDevice, InputSelection
    from src.microphone_test import MeterReading

    test = FakeMicrophoneTest(
        InputSelection(InputDevice(1, "Headset", "WASAPI"), "preferred")
    )
    window = make_microphone_test_window(test)
    window._toggle_microphone_test()
    test.reading = MeterReading(running=False, disconnected=True)

    window._poll_microphone_test()

    assert not window._microphone_test_running
    window.microphone_test_status.configure.assert_called_with(
        text="Microphone disconnected."
    )
    window.microphone_test_button.configure.assert_called_with(text="Test microphone")

    test.reading = MeterReading(running=False)
    test.capturing = True
    window._poll_microphone_test()
    window._poll_microphone_test()

    # Only the change reconfigures the button, which would reset its hover color.
    state_calls = [
        call
        for call in window.microphone_test_button.configure.call_args_list
        if "state" in call.kwargs
    ]
    assert [call.kwargs for call in state_calls] == [{"state": "disabled"}]
    assert window._draw_microphone_meter.call_args.kwargs == {"disabled": True}


@pytest.fixture
def ollama_models_window(monkeypatch):
    """Window whose model loads run only when the test calls the thread target."""
    threads = Mock()
    monkeypatch.setattr(settings_module, "threading", threads)
    monkeypatch.setattr(settings_module, "diagnostics", Mock())
    client = Mock()
    monkeypatch.setattr(settings_module, "OllamaClient", client)
    window = settings_module.SettingsWindow.__new__(settings_module.SettingsWindow)
    window._closed = False
    window.root = Mock()
    window.numeric_vars = make_numeric_vars()
    window.ollama_endpoint_var = FakeValue("http://localhost:11434")
    window.ollama_model_name_var = FakeValue("chat")
    window._ollama_model_menu = Mock()
    window._ollama_refresh_button = Mock()
    window._ollama_model_status_label = Mock()
    window._ollama_models_endpoint = None

    def finish_load():
        threads.Thread.call_args.kwargs["target"]()
        window.root.after.call_args.args[1]()

    return SimpleNamespace(
        window=window,
        installed_models=client.return_value.installed_models,
        finish_load=finish_load,
        choices=lambda: window._ollama_model_menu.configure.call_args.kwargs["values"],
        status=lambda: window._ollama_model_status_label.configure.call_args.kwargs[
            "text"
        ],
    )


def test_ollama_model_picker_lists_only_usable_models(ollama_models_window):
    ui = ollama_models_window
    ui.installed_models.return_value = {
        "chat:latest": True,
        "embed:latest": False,
        "big:9b": True,
    }

    ui.window._refresh_ollama_models()
    ui.finish_load()

    assert ui.choices() == ["big:9b", "chat:latest"]
    assert ui.status() == "2 cleanup models installed."
    ui.window._ollama_refresh_button.configure.assert_called_with(state="normal")


def test_ollama_model_picker_keeps_typed_name_when_loading_fails(ollama_models_window):
    ui = ollama_models_window
    ui.installed_models.side_effect = ConnectionError("refused")

    ui.window._refresh_ollama_models()
    ui.finish_load()

    assert ui.window.ollama_model_name_var.get() == "chat"
    assert ui.status().startswith("Couldn't load models.")
    ui.window._ollama_refresh_button.configure.assert_called_with(state="normal")


def test_changing_endpoint_abandons_its_model_list(ollama_models_window):
    ui = ollama_models_window
    ui.installed_models.return_value = {"chat:latest": True}

    ui.window._refresh_ollama_models()
    ui.window.ollama_endpoint_var.set("http://other-host:11434")
    ui.window._on_ollama_endpoint_changed()
    ui.window._ollama_refresh_button.configure.assert_called_with(state="normal")
    ui.finish_load()

    assert ui.choices() == []
    assert ui.status() == "Click Refresh to list installed models."


def test_rewriting_same_endpoint_keeps_model_list(ollama_models_window):
    ui = ollama_models_window
    ui.installed_models.return_value = {"chat:latest": True}
    ui.window._refresh_ollama_models()
    ui.finish_load()

    ui.window._on_ollama_endpoint_changed()

    assert ui.choices() == ["chat:latest"]
    assert ui.status() == "1 cleanup model installed."


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("missing:7b", "missing:7b isn't installed on this endpoint."),
        ("embed", "embed can't generate text, so it can't clean up dictation."),
    ],
)
def test_ollama_model_status_warns_about_unusable_choice(name, expected):
    models = {"chat:latest": True, "embed:latest": False}

    assert settings_module._ollama_model_status(name, models) == (expected, True)


@pytest.mark.parametrize("name", ["hosted", "hosted:latest"])
def test_ollama_model_status_accepts_model_listed_without_tag(name):
    assert settings_module._ollama_model_status(name, {"hosted": True}) == (
        "1 cleanup model installed.",
        False,
    )
