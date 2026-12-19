"""Display existing keyboard bindings and record a single new shortcut."""

import keyboard

from .hotkey import is_hotkey_valid

_MODIFIERS = ("ctrl", "alt", "alt gr", "shift", "windows")
_FUNCTION_KEYS = {f"f{i}" for i in range(1, 25)}
_COMMON_ACTIONS = {
    "a": "Select All",
    "c": "Copy",
    "v": "Paste",
    "x": "Cut",
    "z": "Undo",
}
_PROMPT = "Press a shortcut…"


def _label(key: str) -> str:
    name = key.strip().lower()
    return {"windows": "Win", "comma": ",", "plus": "+"}.get(name, name.title())


def display_shortcut(value: str) -> str:
    """Keep manually configured multi-step shortcuts readable too."""
    if value in {",", "+"}:
        return value
    return ", ".join(
        " + ".join(_label(key) for key in step.split("+")) for step in value.split(",")
    )


def shortcut_warning(value: str) -> str:
    if "," in value:
        return ""
    keys = {key.strip().lower() for key in value.split("+")}
    if "windows" in keys or keys in (
        {"alt", "tab"},
        {"alt", "shift", "tab"},
        {"alt", "f4"},
    ):
        return f"Saving {display_shortcut(value)} may override a Windows shortcut."
    for key, action in _COMMON_ACTIONS.items():
        if keys == {"ctrl", key}:
            return f"{display_shortcut(value)} may prevent {action} from working in other apps."
    return ""


class ShortcutCapture:
    """Track physical keys until the captured chord has been released."""

    def __init__(self) -> None:
        self.preview = _PROMPT
        self.error = ""
        self.cancelled = False
        self.shortcut: str | None = None
        self._held: dict[int, str] = {}
        self._pending: str | None = None

    def feed(self, event: keyboard.KeyboardEvent) -> None:
        code = event.scan_code
        if self.cancelled or self.shortcut or code is None:
            return

        if event.event_type == keyboard.KEY_UP:
            if self._held.pop(code, None) is None:
                return
            if self._pending:
                if not self._held:
                    self.shortcut = self._pending
            else:
                self._preview_modifiers()
                if not self._held and not self.error:
                    self.error = "Add a non-modifier key."
            return

        if code in self._held:
            return
        name = (event.name or "").lower()
        if name == "esc":
            self.cancelled = True
            return
        key = name.removeprefix("left ").removeprefix("right ")
        if key not in _MODIFIERS:
            key = name
        self._held[code] = key
        if self._pending:
            return

        self.error = ""
        if key in _MODIFIERS:
            self._preview_modifiers()
            return

        modifiers = self._modifiers()
        if not modifiers and key not in _FUNCTION_KEYS:
            self.error = "Include a modifier key."
            return
        # The parser treats literal plus and comma as chord and step separators.
        key = {"+": "plus", ",": "comma"}.get(key, key)
        candidate = "+".join([*modifiers, key])
        if not key or "+" in key or "," in key or not is_hotkey_valid(candidate):
            self.error = "Try a different key."
            return
        self._pending = candidate
        self.preview = display_shortcut(candidate)

    def _modifiers(self) -> list[str]:
        return [name for name in _MODIFIERS if name in self._held.values()]

    def _preview_modifiers(self) -> None:
        modifiers = self._modifiers()
        self.preview = (
            display_shortcut("+".join(modifiers)) + " + …" if modifiers else _PROMPT
        )
