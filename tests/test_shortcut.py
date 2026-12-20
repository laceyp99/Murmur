import sys

import keyboard
import pytest

from src.shortcut import ShortcutCapture, display_shortcut, shortcut_warning


@pytest.fixture(autouse=True)
def keyboard_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    # Linux's keyboard backend needs console access to read the keymap in CI.
    if sys.platform != "win32":
        modifiers = ("ctrl", "shift", "alt", "alt gr", "windows")
        keys = (*modifiers, "space", "c", "z", "comma", "plus", "f1", "f24")
        monkeypatch.setattr(
            keyboard, "key_to_scan_codes", lambda key: (keys.index(key) + 1,)
        )


def press(capture: ShortcutCapture, code: int, name: str) -> None:
    capture.feed(keyboard.KeyboardEvent(keyboard.KEY_DOWN, code, name=name))


def release(capture: ShortcutCapture, code: int) -> None:
    capture.feed(keyboard.KeyboardEvent(keyboard.KEY_UP, code))


def chord(*keys: str) -> ShortcutCapture:
    capture = ShortcutCapture()
    for code, name in enumerate(keys, start=1):
        press(capture, code, name)
    for code in range(len(keys), 0, -1):
        release(capture, code)
    return capture


def test_preview_and_completion_wait_for_physical_releases() -> None:
    capture = ShortcutCapture()
    assert capture.preview == "Press a shortcut…"
    press(capture, 54, "right shift")
    press(capture, 29, "left ctrl")
    assert capture.preview == "Ctrl + Shift + …"
    press(capture, 57, "space")
    assert capture.preview == "Ctrl + Shift + Space"
    release(capture, 54)
    release(capture, 29)
    press(capture, 57, "space")
    assert capture.shortcut is None
    release(capture, 57)
    assert capture.shortcut == "ctrl+shift+space"
    assert not capture.error


def test_invalid_attempts_clear_on_retry() -> None:
    capture = chord("a")
    assert capture.error == "Include a modifier key."
    assert capture.shortcut is None
    press(capture, 56, "alt")
    assert not capture.error
    press(capture, 42, "shift")
    release(capture, 42)
    assert capture.preview == "Alt + …"
    release(capture, 56)
    assert capture.error == "Add a non-modifier key."
    assert capture.shortcut is None
    press(capture, 91, "left windows")
    assert capture.preview == "Win + …"
    assert not capture.error
    press(capture, 46, "c")
    release(capture, 46)
    assert capture.shortcut is None
    release(capture, 91)
    assert capture.shortcut == "windows+c"


@pytest.mark.parametrize(
    ("name", "modifier"), [("right ctrl", "ctrl"), ("alt gr", "alt gr")]
)
def test_windows_modifier_names(name: str, modifier: str) -> None:
    assert chord(name, "space").shortcut == f"{modifier}+space"


@pytest.mark.parametrize("key", ["f1", "f24"])
def test_standalone_function_key(key: str) -> None:
    assert chord(key).shortcut == key


@pytest.mark.parametrize("key", ["f25", "space"])
def test_plain_key_requires_modifier(key: str) -> None:
    capture = chord(key)
    assert capture.shortcut is None
    assert capture.error == "Include a modifier key."


@pytest.mark.parametrize(("key", "alias"), [(",", "comma"), ("+", "plus")])
def test_punctuation_stays_in_one_step(key: str, alias: str) -> None:
    capture = chord("left alt", key)
    assert capture.shortcut == f"alt+{alias}"
    assert display_shortcut(capture.shortcut) == f"Alt + {key}"
    assert len(keyboard.parse_hotkey(capture.shortcut)) == 1


def test_unknown_key_can_retry_with_modifier_still_held() -> None:
    capture = ShortcutCapture()
    press(capture, 29, "ctrl")
    press(capture, 255, "unmapped key")
    release(capture, 255)
    assert capture.error
    press(capture, 44, "z")
    assert not capture.error
    release(capture, 44)
    release(capture, 29)
    assert capture.shortcut == "ctrl+z"


def test_escape_cancels_while_holding_modifiers() -> None:
    capture = chord("ctrl", "escape")
    assert capture.cancelled
    assert capture.shortcut is None


def test_display_existing_sequence_and_warn_only_for_common_chords() -> None:
    assert display_shortcut("ctrl+k, ctrl+c") == "Ctrl + K, Ctrl + C"
    assert "Copy" in shortcut_warning("ctrl+c")
    assert "Undo" in shortcut_warning("ctrl+z")
    assert not shortcut_warning("ctrl+k, ctrl+c")
    assert not shortcut_warning("ctrl+shift+space")
    assert not shortcut_warning("windows+d, ctrl+c")


@pytest.mark.parametrize("value", ["alt+tab", "alt+shift+tab", "alt+f4", "windows+d"])
def test_window_shortcuts_warn_before_save(value: str) -> None:
    assert "Windows shortcut" in shortcut_warning(value)
