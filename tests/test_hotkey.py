import threading
from types import SimpleNamespace
from unittest.mock import Mock

import keyboard
import pytest

from src import hotkey as hotkey_module
from src.hotkey import HotkeyManager, HotkeyState


@pytest.fixture
def hotkey_events(monkeypatch):
    """Exercise the real keyboard dispatcher without installing a Windows hook."""
    codes = {"ctrl": 29, "shift": 42, "space": 57, "enter": 28, "a": 30}
    monkeypatch.setattr(keyboard._os_keyboard, "init", lambda: None)
    listener = keyboard._KeyboardListener()
    listener.init()
    monkeypatch.setattr(listener, "start_if_necessary", lambda: None)
    monkeypatch.setattr(keyboard, "_listener", listener)
    monkeypatch.setattr(keyboard, "_pressed_events", {})
    monkeypatch.setattr(keyboard, "_logically_pressed_keys", {})
    monkeypatch.setattr(keyboard, "_hooks", {})
    monkeypatch.setattr(keyboard, "_hotkeys", {})
    monkeypatch.setattr(
        keyboard,
        "key_to_scan_codes",
        lambda key: (codes[key.casefold()] if isinstance(key, str) else key,),
    )
    monkeypatch.setattr(keyboard, "is_modifier", lambda code: code in {29, 42})
    monkeypatch.setattr(keyboard, "press", lambda key: None)
    monkeypatch.setattr(keyboard, "release", lambda key: None)
    monkeypatch.setattr(
        hotkey_module, "get_config", lambda: SimpleNamespace(hotkey="ctrl+shift+space")
    )
    manager = HotkeyManager()
    states = []
    assert manager.register(on_state_change=states.append)

    def dispatch(name, event_type):
        return listener.direct_callback(
            keyboard.KeyboardEvent(event_type, codes[name], name=name)
        )

    yield manager, states, dispatch, listener
    manager.unregister()


@pytest.mark.parametrize(
    "release_order",
    [
        ("ctrl", "shift", "space"),
        ("shift", "space", "ctrl"),
        ("space", "ctrl", "shift"),
    ],
)
def test_hotkey_consumes_space_release_in_any_order(hotkey_events, release_order):
    manager, states, dispatch, _ = hotkey_events
    for expected_state in (HotkeyState.RECORDING, HotkeyState.PROCESSING):
        for key in ("ctrl", "shift", "space"):
            assert not dispatch(key, keyboard.KEY_DOWN)
        for key in release_order:
            assert not dispatch(key, keyboard.KEY_UP)
        assert manager.get_state() == expected_state
    assert states == [HotkeyState.RECORDING, HotkeyState.PROCESSING]
    manager.set_idle()
    assert dispatch("space", keyboard.KEY_DOWN)
    assert dispatch("space", keyboard.KEY_UP)


def test_hotkey_consumes_repeats_after_modifiers_are_released(hotkey_events):
    manager, states, dispatch, _ = hotkey_events
    for key in ("ctrl", "shift", "space"):
        dispatch(key, keyboard.KEY_DOWN)
    for _ in range(3):
        assert not dispatch("space", keyboard.KEY_DOWN)
    dispatch("ctrl", keyboard.KEY_UP)
    dispatch("shift", keyboard.KEY_UP)
    assert not dispatch("space", keyboard.KEY_DOWN)
    assert not dispatch("space", keyboard.KEY_UP)
    assert states == [HotkeyState.RECORDING]
    assert manager.get_state() == HotkeyState.RECORDING


def test_unmatched_chord_and_typing_pass_through(hotkey_events):
    _, states, dispatch, _ = hotkey_events
    dispatch("ctrl", keyboard.KEY_DOWN)
    assert dispatch("space", keyboard.KEY_DOWN)
    assert dispatch("space", keyboard.KEY_UP)
    dispatch("ctrl", keyboard.KEY_UP)
    assert dispatch("a", keyboard.KEY_DOWN)
    assert dispatch("a", keyboard.KEY_UP)
    assert states == []


@pytest.mark.parametrize("repeat_count", [0, 3])
@pytest.mark.parametrize(
    "release_order", [("ctrl", "shift", "space"), ("space", "ctrl", "shift")]
)
def test_space_pressed_before_modifiers_keeps_its_release(
    hotkey_events, repeat_count, release_order
):
    manager, states, dispatch, _ = hotkey_events
    assert dispatch("space", keyboard.KEY_DOWN)
    dispatch("ctrl", keyboard.KEY_DOWN)
    dispatch("shift", keyboard.KEY_DOWN)
    for _ in range(repeat_count):
        assert dispatch("space", keyboard.KEY_DOWN)
    for key in release_order:
        accepted = dispatch(key, keyboard.KEY_UP)
        if key == "space":
            assert accepted
    assert manager.get_state() == HotkeyState.IDLE
    assert states == []
    for key in ("ctrl", "shift", "space"):
        dispatch(key, keyboard.KEY_DOWN)
    assert manager.get_state() == HotkeyState.RECORDING


def test_only_final_fresh_key_is_consumed_in_multi_key_chord(hotkey_events):
    manager, states, dispatch, _ = hotkey_events
    manager.unregister()
    manager.config.hotkey = "ctrl+space+a"
    assert manager.register(on_state_change=states.append)
    dispatch("ctrl", keyboard.KEY_DOWN)
    assert dispatch("space", keyboard.KEY_DOWN)
    assert not dispatch("a", keyboard.KEY_DOWN)
    dispatch("ctrl", keyboard.KEY_UP)
    assert dispatch("space", keyboard.KEY_UP)
    assert not dispatch("a", keyboard.KEY_UP)
    assert states == [HotkeyState.RECORDING]


def test_unregister_removes_only_owned_hooks(hotkey_events):
    manager, _, dispatch, listener = hotkey_events

    def unrelated(event):
        return True

    remove_unrelated = keyboard.hook_key("space", unrelated, suppress=True)
    manager.unregister()
    assert listener.blocking_keys[57] == [unrelated]
    assert not any(listener.blocking_hotkeys.values())
    assert dispatch("space", keyboard.KEY_DOWN)
    assert dispatch("space", keyboard.KEY_UP)
    remove_unrelated()


def test_failed_registration_removes_partial_hooks(hotkey_events, monkeypatch, capsys):
    manager, _, _, listener = hotkey_events
    manager.unregister()
    manager.config.hotkey = "Ctrl+Shift+Space"

    def fail(*args, **kwargs):
        raise RuntimeError("hook unavailable")

    register = Mock(side_effect=fail)
    monkeypatch.setattr(keyboard, "add_hotkey", register)
    assert not manager.register()
    register.assert_called_once()
    output = capsys.readouterr().out
    assert "Failed to register hotkey." in output
    assert "hook unavailable" not in output
    assert not manager.is_registered()
    assert not any(listener.blocking_keys.values())


def _press(dispatch, *keys: str) -> None:
    for key in keys:
        dispatch(key, keyboard.KEY_DOWN)
    for key in reversed(keys):
        dispatch(key, keyboard.KEY_UP)


@pytest.fixture
def shortcut_window(hotkey_events, monkeypatch):
    from src import settings_gui

    manager, _, _, _ = hotkey_events
    monkeypatch.setattr(settings_gui, "_foreground_window", lambda: 42)
    window = settings_gui.SettingsWindow.__new__(settings_gui.SettingsWindow)
    window._closed = False
    window._hotkeys = manager, Mock()
    window.root = Mock()
    window.root.wm_frame.return_value = "0x2a"
    window._change_button = Mock()
    window._shortcut_label = Mock()
    window._shortcut_hint = Mock()
    window.hotkey_var = Mock()
    window.hotkey_var.get.return_value = manager.active_hotkey
    return window


@pytest.mark.parametrize("keys", [("ctrl", "shift", "space"), ("ctrl", "a")])
def test_capture_does_not_toggle_or_replace_active_binding(
    shortcut_window, hotkey_events, keys
):
    manager, states, dispatch, _ = hotkey_events
    window = shortcut_window
    window._toggle_capture()
    _press(dispatch, *keys)
    window.root.after.call_args.args[1]()
    window.hotkey_var.set.assert_called_once_with("+".join(keys))
    assert manager.active_hotkey == "ctrl+shift+space"
    assert states == []
    _press(dispatch, "ctrl", "shift", "space")
    assert states == [HotkeyState.RECORDING]


@pytest.mark.parametrize("exit_action", ["cancel", "click", "blur", "close"])
def test_abandon_capture_drops_queued_shortcut_and_restores_dictation(
    shortcut_window, hotkey_events, exit_action
):
    _, states, dispatch, _ = hotkey_events
    window = shortcut_window
    window._toggle_capture()
    poll = window.root.after.call_args.args[1]
    _press(dispatch, "ctrl", "a")
    if exit_action == "cancel":
        window._toggle_capture()
    elif exit_action == "click":
        window._cancel_on_click(SimpleNamespace(widget="save"))
    elif exit_action == "blur":
        window._cancel_on_blur(SimpleNamespace(widget=window.root))
    else:
        window._close()
    poll()
    window.hotkey_var.set.assert_not_called()
    _press(dispatch, "ctrl", "shift", "space")
    assert states == [HotkeyState.RECORDING]


def test_capture_cannot_intercept_stop_when_recording_starts_before_click(
    shortcut_window, hotkey_events
):
    _, states, dispatch, _ = hotkey_events
    _press(dispatch, "ctrl", "shift", "space")
    shortcut_window._toggle_capture()
    _press(dispatch, "ctrl", "shift", "space")
    assert states == [HotkeyState.RECORDING, HotkeyState.PROCESSING]
    shortcut_window._poll_shortcut_state()
    shortcut_window._change_button.configure.assert_called_with(state="disabled")
    hotkey_events[0].set_idle()
    shortcut_window._poll_shortcut_state()
    shortcut_window._change_button.configure.assert_called_with(state="normal")


def test_shortcut_capture_passes_input_through_after_foreground_switch(
    shortcut_window, hotkey_events, monkeypatch
):
    from src import settings_gui

    _, _, dispatch, _ = hotkey_events
    shortcut_window._toggle_capture()
    monkeypatch.setattr(settings_gui, "_foreground_window", lambda: 99)
    monkeypatch.setattr(settings_gui.sys, "platform", "win32")
    assert dispatch("a", keyboard.KEY_DOWN)
    assert dispatch("a", keyboard.KEY_UP)
    shortcut_window._end_capture()


def test_failed_startup_uses_default_until_saved_preference_works(
    hotkey_events, monkeypatch
):
    manager, states, dispatch, listener = hotkey_events
    manager.unregister()
    manager.config.hotkey = "ctrl+enter"
    add = keyboard.add_hotkey

    def unavailable(hotkey, callback, **kwargs):
        if hotkey == "ctrl+enter":
            raise RuntimeError("busy")
        return add(hotkey, callback, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(keyboard, "add_hotkey", unavailable)
        assert manager.register(on_state_change=states.append)
    assert manager.active_hotkey == "ctrl+shift+space"
    assert manager.config.hotkey == "ctrl+enter"
    assert not listener.blocking_keys[28]
    save = Mock(return_value=True)
    with monkeypatch.context() as patch:
        patch.setattr(keyboard, "add_hotkey", unavailable)
        for _ in range(2):
            assert manager.apply_hotkey(manager.config.hotkey, save) == "failed"
    assert states == []
    _press(dispatch, "ctrl", "shift", "space")
    assert states == [HotkeyState.RECORDING]
    manager.set_idle()
    states.clear()
    save.reset_mock()
    assert manager.apply_hotkey(manager.config.hotkey, save) == "saved"
    save.assert_called_once_with(True)
    _press(dispatch, "ctrl", "shift", "space")
    assert states == []
    _press(dispatch, "ctrl", "enter")
    assert states == [HotkeyState.RECORDING]


def test_recovery_from_no_binding_preserves_start_stop_callbacks(
    hotkey_events, monkeypatch
):
    manager, _, dispatch, _ = hotkey_events
    manager.unregister()
    manager.config.hotkey = "invalid"
    started = threading.Event()
    stopped = threading.Event()
    with monkeypatch.context() as patch:
        patch.setattr(keyboard, "add_hotkey", Mock(side_effect=RuntimeError))
        assert not manager.register(
            on_start=lambda request: started.set(),
            on_stop=lambda request, committed: stopped.set(),
        )
    assert manager.active_hotkey is None
    save = Mock(return_value=True)
    assert manager.apply_hotkey("invalid", save) == "failed"
    save.assert_called_once_with(False)
    assert manager.active_hotkey == "ctrl+shift+space"
    _press(dispatch, "ctrl", "shift", "space")
    assert started.wait(2)
    _press(dispatch, "ctrl", "shift", "space")
    assert stopped.wait(2)


@pytest.mark.parametrize("saved", [True, False])
def test_replacement_sharing_a_key_is_atomic(hotkey_events, saved):
    manager, states, dispatch, listener = hotkey_events

    def save(include_hotkey: bool) -> bool:
        assert include_hotkey
        _press(dispatch, "ctrl", "space")
        _press(dispatch, "ctrl", "shift", "space")
        assert states == []
        return saved

    result = manager.apply_hotkey("ctrl+space", save)
    assert result == ("saved" if saved else "unsaved")
    assert manager.active_hotkey == ("ctrl+space" if saved else "ctrl+shift+space")
    _press(dispatch, "ctrl", "space")
    assert states == ([HotkeyState.RECORDING] if saved else [])
    _press(dispatch, "ctrl", "shift", "space")
    assert states == [HotkeyState.RECORDING]
    manager.unregister()
    assert not any(listener.blocking_keys.values())
    assert not any(listener.blocking_hotkeys.values())


def test_registration_failure_preserves_working_custom_binding(
    hotkey_events, monkeypatch
):
    manager, states, dispatch, listener = hotkey_events
    assert manager.apply_hotkey("ctrl+enter", lambda _: True) == "saved"
    add = Mock(side_effect=RuntimeError)
    monkeypatch.setattr(keyboard, "add_hotkey", add)
    save = Mock(return_value=True)
    assert manager.apply_hotkey("ctrl+space", save) == "failed"
    save.assert_called_once_with(False)
    add.assert_called_once()
    assert not listener.blocking_keys[57]
    assert manager.active_hotkey == "ctrl+enter"
    _press(dispatch, "ctrl", "enter")
    assert states == [HotkeyState.RECORDING]


@pytest.mark.parametrize("busy", ["recording", "processing", "stopped"])
def test_busy_saves_other_settings_without_rebinding(hotkey_events, monkeypatch, busy):
    manager, _, dispatch, _ = hotkey_events
    if busy == "recording":
        _press(dispatch, "ctrl", "shift", "space")
    elif busy == "processing":
        manager.set_processing()
    else:
        manager.stop_requests()
    add = Mock()
    monkeypatch.setattr(keyboard, "add_hotkey", add)
    save = Mock(return_value=True)
    assert manager.apply_hotkey(manager.config.hotkey, save) == "saved"
    save.assert_called_once_with(True)
    save.reset_mock()
    manager.config.hotkey = "ctrl+enter"
    assert manager.apply_hotkey(manager.config.hotkey, save) == "busy"
    save.assert_called_once_with(False)
    add.assert_not_called()
    assert manager.active_hotkey == "ctrl+shift+space"


def test_unregister_removes_every_activation_key_hook(hotkey_events):
    manager, _, _, listener = hotkey_events
    manager.unregister()
    manager.config.hotkey = "ctrl+space+a"
    assert manager.register()
    assert listener.blocking_keys[30]
    assert listener.blocking_keys[57]
    manager.unregister()
    assert not any(listener.blocking_keys.values())


def test_sequence_hotkey_retains_library_release_handling(hotkey_events):
    manager, states, dispatch, _ = hotkey_events
    manager.unregister()
    manager.config.hotkey = "a, enter"
    assert manager.register(on_state_change=states.append)
    for _ in range(2):
        for key in ("a", "enter"):
            assert not dispatch(key, keyboard.KEY_DOWN)
            assert not dispatch(key, keyboard.KEY_UP)
    assert states == [HotkeyState.RECORDING, HotkeyState.PROCESSING]


def test_second_press_cancels_request_before_start_callback_initializes(hotkey_events):
    manager, _, dispatch, _ = hotkey_events
    manager.unregister()
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    requests = []
    outcomes = []

    def start(request):
        requests.append(request)
        entered.set()
        assert release.wait(2)
        outcomes.append(request.commit_capture())
        finished.set()

    manager.config.hotkey = "ctrl+shift+space"
    assert manager.register(on_start=start, on_stop=lambda request, committed: None)
    try:
        for key in ("ctrl", "shift", "space"):
            dispatch(key, keyboard.KEY_DOWN)
        assert entered.wait(2)
        for key in ("ctrl", "shift", "space"):
            dispatch(key, keyboard.KEY_UP)
        for key in ("ctrl", "shift", "space"):
            dispatch(key, keyboard.KEY_DOWN)
        assert requests[0].cancelled.is_set()
        release.set()
        assert finished.wait(2)
    finally:
        release.set()
    assert outcomes == [False]


def test_update_restart_blocks_hotkey_only_when_idle():
    manager = HotkeyManager()
    manager._on_hotkey_pressed()

    assert manager.get_state() is HotkeyState.RECORDING
    assert manager.stop_requests_if_idle() is False

    manager.set_idle()
    assert manager.stop_requests_if_idle() is True
    manager._on_hotkey_pressed()
    assert manager.get_state() is HotkeyState.IDLE

    manager.resume_requests()
    manager._on_hotkey_pressed()
    assert manager.get_state() is HotkeyState.RECORDING
