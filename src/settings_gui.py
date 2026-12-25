"""Settings GUI for murmur using customtkinter."""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import weakref
from ctypes import wintypes
from datetime import datetime
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import customtkinter as ctk
import keyboard
from PIL import Image

from . import diagnostics, updater
from .assets import get_app_icon_path, get_logo_path
from .autostart import is_autostart_enabled, set_autostart
from .build_info import get_build_info
from .config import ConfigError, get_config, get_training_data_dir
from .hotkey import HotkeyState, is_hotkey_valid
from .input_devices import (
    input_backend,
    input_status,
    list_input_devices,
    resolve_input_device,
)
from .llm_postprocess import (
    OllamaClient,
    canonical_model_name,
    check_ollama_connection,
)
from .logger import get_logger
from .microphone_test import (
    METER_FLOOR_DBFS,
    METER_SCALE_DBFS,
    METER_SEGMENTS,
    MeterBallistics,
    lit_segments,
    segment_zone,
)
from .recording_overlay import RecordingOverlay
from .settings_schema import (
    SETTINGS_BY_KEY,
    TAB_ORDER,
    NumericSettingError,
    normalize_value,
    parse_numeric_text,
    settings_for_tab,
)
from .shortcut import ShortcutCapture, display_shortcut, shortcut_warning
from .statistics_view import (
    MUTED_TEXT,
    build_statistics_view,
    render_statistics,
    write_statistics_csv,
)
from .usage_stats import StatisticsBusyError, get_usage_stats
from .windows_identity import (
    configure_windows_app_identity as _configure_windows_app_identity,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path
    from types import EllipsisType

    import numpy as np

    from .hotkey import HotkeyManager
    from .input_devices import InputSelection
    from .llm_postprocess import OllamaConnectionCheck
    from .microphone_test import MicrophoneTest, Zone
    from .settings_schema import SettingMetadata

_UPDATE_BUTTON_TEXT = "↻ Check for updates"
_UPDATE_STATUS = {
    updater.UpdateState.UNAVAILABLE: "Updates require the installed version",
    updater.UpdateState.IDLE: "",
    updater.UpdateState.CHECKING: "Checking for updates…",
    updater.UpdateState.UP_TO_DATE: "Up to date",
    updater.UpdateState.READY: "Update ready: restart from the tray",
    updater.UpdateState.FAILED: "Couldn't check for updates",
}


def _update_view(state: updater.UpdateState) -> tuple[bool, str]:
    """Return (button enabled, status text) for an updater state."""
    enabled = state in (
        updater.UpdateState.IDLE,
        updater.UpdateState.UP_TO_DATE,
        updater.UpdateState.FAILED,
    )
    return enabled, _UPDATE_STATUS[state]


def _format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


_OUTLINE_BUTTON: dict[str, Any] = {
    "fg_color": "transparent",
    "border_width": 1,
    "border_color": ("gray55", "gray40"),
    "text_color": ("gray10", "gray90"),
    "hover_color": ("gray78", "gray25"),
}
# Destructive actions: outlined in red so they stand apart from normal buttons.
_DANGER_BUTTON: dict[str, Any] = {
    **_OUTLINE_BUTTON,
    "border_color": ("#C0392B", "#C94B4B"),
    "text_color": ("#B03A2E", "#FF8A80"),
    "hover_color": ("#F6D5D1", "#4A2323"),
}

_INVALID_RESTART_COMPARE_VALUE = object()
_APP_DISPLAY_NAME = "murmur"
_SETTINGS_TITLE = "murmur settings"
_SETTINGS_WINDOW_GEOMETRY = "760x700"
_SETTINGS_WINDOW_MIN_SIZE = (700, 640)
_IMAGE_ICON = 1
_LR_LOADFROMFILE = 0x00000010
_WM_SETICON = 0x0080
_ICON_SMALL = 0
_ICON_BIG = 1
_GCLP_HICON = -14
_GCLP_HICONSM = -34


class _MonitorInfo(ctypes.Structure):
    """Receive the opening monitor's bounds and taskbar-free work area."""

    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def _settings_window_dimensions(
    work_size: tuple[int, int], decoration_size: tuple[int, int], scaling: float
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Cap logical client dimensions to the available physical work area."""
    max_width, max_height = (
        max(1, math.floor((work - decoration - 16) / scaling))
        for work, decoration in zip(work_size, decoration_size, strict=True)
    )
    width, height = map(int, _SETTINGS_WINDOW_GEOMETRY.split("x"))
    min_width, min_height = _SETTINGS_WINDOW_MIN_SIZE
    size = min(width, max_width), min(height, max_height)
    minimum = min(min_width, max_width), min(min_height, max_height)
    return size, minimum


def _fit_settings_window(window: tk.Tk | tk.Toplevel) -> None:
    """Fit a newly laid-out Windows settings window to its monitor's work area."""
    if sys.platform != "win32":
        return

    try:
        window.update_idletasks()
        user32 = ctypes.windll.user32
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        hwnd = user32.GetAncestor(window.winfo_id(), 2)  # GA_ROOT
        user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.MonitorFromWindow.restype = wintypes.HANDLE
        monitor = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        user32.GetMonitorInfoW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_MonitorInfo),
        ]
        user32.GetMonitorInfoW.restype = wintypes.BOOL
        info = _MonitorInfo()
        info.cbSize = ctypes.sizeof(info)
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        outer, client = wintypes.RECT(), wintypes.RECT()
        if not (
            hwnd
            and monitor
            and user32.GetMonitorInfoW(monitor, ctypes.byref(info))
            and user32.GetWindowRect(hwnd, ctypes.byref(outer))
            and user32.GetClientRect(hwnd, ctypes.byref(client))
        ):
            return

        # CustomTkinter reports logical geometry; Win32 reports physical client size.
        # Measuring the ratio also respects CustomTkinter's custom window scaling.
        logical_width = int(window.geometry().split("x", 1)[0])
        if logical_width <= 0 or client.right <= 0:
            return
        scaling = client.right / logical_width
        work = info.rcWork
        size, minimum = _settings_window_dimensions(
            (work.right - work.left, work.bottom - work.top),
            (
                outer.right - outer.left - client.right,
                outer.bottom - outer.top - client.bottom,
            ),
            scaling,
        )
        window.minsize(*minimum)
        window.geometry(f"{size[0]}x{size[1]}")
        window.update_idletasks()

        # Clamp the outer position too, including monitors with negative coordinates.
        if user32.GetWindowRect(hwnd, ctypes.byref(outer)):
            x = max(work.left, min(outer.left, work.right - (outer.right - outer.left)))
            y = max(work.top, min(outer.top, work.bottom - (outer.bottom - outer.top)))
            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            user32.SetWindowPos(hwnd, None, x, y, 0, 0, 0x0015)
            # SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE
    except (AttributeError, OSError, tk.TclError):
        return


def _restart_compare_value(value: object, setting: SettingMetadata) -> object:
    """Coerce without clamping so restart warnings catch clamped or repaired saves."""
    if setting.control == "number":
        try:
            if not isinstance(value, (str, int, float)):
                return _INVALID_RESTART_COMPARE_VALUE
            return round(float(value))
        except (TypeError, ValueError, OverflowError):
            return _INVALID_RESTART_COMPARE_VALUE
    if setting.control == "select":
        return "" if value is None else str(value).strip()
    return normalize_value(value, setting)


def _is_whisper_language(lang: str) -> bool:
    """Return whether lang is a Whisper language code or name, ignoring case."""
    from whisper.tokenizer import LANGUAGES

    valid_languages = {code.lower() for code in LANGUAGES} | {
        name.lower() for name in LANGUAGES.values()
    }
    return lang.lower() in valid_languages


def _slider_number_of_steps(setting: SettingMetadata) -> int | None:
    if (
        setting.step is None
        or setting.min_value is None
        or setting.max_value is None
        or setting.step <= 0
    ):
        return None
    return round((setting.max_value - setting.min_value) / setting.step)


class _SettingsWindowService:
    """Own the single CustomTk root and focus or create one settings window."""

    def __init__(self, master: ctk.CTk) -> None:
        self.master = master
        self.window: SettingsWindow | None = None

    def show(self) -> None:
        if self.window is not None and self.window.is_open():
            self.window.focus()
            return

        self.window = SettingsWindow(master=self.master, on_close=self._clear_window)
        self.window.focus()

    def _clear_window(self, window: SettingsWindow) -> None:
        if self.window is window:
            self.window = None


# The UI thread serves both the settings window and the recording overlay.
_SHOW_SETTINGS_REQUEST = "show"
_OVERLAY_REQUEST = "overlay"
_CLOSE_OVERLAY_REQUEST = "overlay_close"
_FOCUS_RECHECK_MS = 250

type _UIRequest = (
    Literal["show", "overlay_close"] | tuple[Literal["overlay"], str, int | None, str]
)
_settings_requests: queue.Queue[_UIRequest] = queue.Queue()
_ollama_connection_test_results = queue.Queue()
_settings_thread: threading.Thread | None = None
_settings_thread_lock = threading.Lock()
_overlay_unavailable = False
# Startup notice banner colors as (light, dark) pairs.
_NOTICE_FILL = ("#FFF4D6", "#3A2C13")
_NOTICE_BORDER = ("#B7791F", "#A87928")
_NOTICE_ACCENT = ("#704400", "#FFD27F")
_NOTICE_TEXT = ("#5D431B", "#F1D8AA")
_NOTICE_HOVER = ("#F0DCA9", "#57421E")
# Microphone test meter colors as (light, dark) pairs.
_METER_LIT: dict[Zone, tuple[str, str]] = {
    "green": ("#2E9E4F", "#3FBF66"),
    "yellow": ("#C99A06", "#E8B923"),
    "red": ("#C62828", "#EF5350"),
}
_METER_UNLIT = ("gray74", "gray30")
_METER_DISABLED = ("gray80", "gray23")
_METER_SCALE_TEXT = ("gray40", "gray60")
_METER_BACKGROUND = ("gray86", "gray17")  # the General tab's fill
_METER_BAR_HEIGHT = 8
_METER_SCALE_GAP = 3
_METER_POLL_MS = 50
_MICROPHONE_TEST_TEXT = "Test microphone"

_overlay_cancel_callback: Callable[[int | None], None] | None = None
_overlay_recovery_callback: Callable[[int, bool], None] | None = None
_overlay_audio_source: Callable[[int], list[np.ndarray]] | None = None
_overlay_recording_limit: float | None = None
_settings_failure_callback: Callable[[], None] | None = None
_hotkeys: tuple[HotkeyManager, Callable[[], None]] | None = None
_microphone_test: MicrophoneTest | None = None


def set_hotkey_manager(manager: HotkeyManager, on_change: Callable[[], None]) -> None:
    """Connect Settings to the live shortcut and tray."""
    global _hotkeys
    _hotkeys = manager, on_change


def set_microphone_test(test: MicrophoneTest | None) -> None:
    """Connect Settings to the app's microphone test."""
    global _microphone_test
    _microphone_test = test


def set_overlay_cancel_callback(callback: Callable[[int | None], None] | None) -> None:
    """Register cancellation without creating the UI or capturing an old callback."""
    global _overlay_cancel_callback
    _overlay_cancel_callback = callback


def set_overlay_recovery_callback(callback: Callable[[int, bool], None] | None) -> None:
    """Register how the app handles a retry or discard for a failed session."""
    global _overlay_recovery_callback
    _overlay_recovery_callback = callback


def set_overlay_audio_source(
    source: Callable[[int], list[np.ndarray]] | None,
) -> None:
    """Register where the overlay reads recent audio blocks for its bars."""
    global _overlay_audio_source
    _overlay_audio_source = source


def set_overlay_recording_limit(seconds: float | None) -> None:
    """Register the maximum recording duration the overlay counts down to."""
    global _overlay_recording_limit
    _overlay_recording_limit = seconds


def _read_overlay_audio(count: int) -> list[np.ndarray]:
    source = _overlay_audio_source
    return source(count) if source is not None else []


def set_settings_failure_callback(callback: Callable[[], None] | None) -> None:
    """Register how the app reports that the Settings UI could not start."""
    global _settings_failure_callback
    _settings_failure_callback = callback


def _dispatch_overlay_cancel(session: int | None) -> None:
    callback = _overlay_cancel_callback
    if callback is not None:
        threading.Thread(
            target=_run_overlay_cancel, args=(callback, session), daemon=True
        ).start()


def _run_overlay_cancel(
    callback: Callable[[int | None], None], session: int | None
) -> None:
    try:
        callback(session)
    except Exception as exc:
        diagnostics.warning("Overlay cancellation failed.", exception=exc)


def _drain_settings_requests() -> list[_UIRequest]:
    drained = []
    while True:
        try:
            drained.append(_settings_requests.get_nowait())
        except queue.Empty:
            return drained


def _report_settings_ui_failure(exc: Exception) -> None:
    diagnostics.error("Failed to open settings.", exception=exc)
    callback = _settings_failure_callback
    if callback is not None:
        try:
            callback()
        except Exception as exc:
            diagnostics.warning("Settings failure report failed.", exception=exc)


def _report_overlay_unavailable(exc: Exception) -> None:
    """Disable overlay requests after the UI thread cannot start for them."""
    global _overlay_unavailable

    if _overlay_unavailable:
        return
    _overlay_unavailable = True
    diagnostics.warning("Recording overlay unavailable.", exception=exc)


def _foreground_window() -> int | None:
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        return user32.GetForegroundWindow()
    except (AttributeError, OSError):
        return None


def _listen_for_shortcut(
    window: int, events: queue.SimpleQueue[keyboard.KeyboardEvent]
) -> Callable[[], None]:
    held: set[int] = set()

    def intercept(event: keyboard.KeyboardEvent) -> bool:
        # Runs before the dictation hook. Never call Tk on the listener thread
        # or swallow input for another window while FocusOut is pending.
        if event.scan_code is None or (
            sys.platform == "win32" and _foreground_window() != window
        ):
            return True
        if event.event_type == keyboard.KEY_DOWN:
            held.add(event.scan_code)
        elif event.scan_code not in held:
            return True
        else:
            held.remove(event.scan_code)
        events.put(event)
        return False

    return keyboard.hook(intercept, suppress=True)


def _return_foreground(previous: int | None, root: tk.Tk) -> None:
    """Give focus back if creating the hidden root activated it.

    CustomTkinter briefly maps a new root on Windows. Without this, starting the
    UI thread for the overlay could pull focus from the app being dictated into.
    Only the hidden root is checked, so a real Murmur window such as Settings
    never has its focus taken away.
    """
    if not previous:
        return
    try:
        user32 = ctypes.windll.user32
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL

        root_window = int(root.wm_frame(), 16)
        if _foreground_window() == root_window and user32.IsWindow(previous):
            user32.SetForegroundWindow(previous)
    except (AttributeError, OSError, ValueError, tk.TclError):
        return


def _process_ui_request(
    request: _UIRequest, service: _SettingsWindowService, overlay: RecordingOverlay
) -> None:
    if request == _SHOW_SETTINGS_REQUEST:
        service.show()
    elif request == _CLOSE_OVERLAY_REQUEST:
        overlay.close()
    elif isinstance(request, tuple) and request[0] == _OVERLAY_REQUEST:
        overlay.request(*request[1:])


def _configure_customtkinter() -> None:
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")


class _CenteredOptionMenu(ctk.CTkOptionMenu):
    """Option menu whose arrow sits in the middle of its darker square."""

    def _draw(self, no_color_updates: bool = False) -> None:
        super()._draw(no_color_updates)
        # The glyph CustomTkinter draws the arrow with has its ink about a
        # tenth of its size right of center. _draw resets the coordinates
        # each time, so this nudge never accumulates.
        size = self._apply_widget_scaling(self._current_height / 3)
        self._canvas.move("dropdown_arrow", -round(size / 10), 0)


def _microphone_test_text(
    selection: InputSelection, preference: dict[str, str] | None
) -> str:
    """Name the device being metered, and the one it replaced on fallback."""
    text = f"Testing: {selection.device.label}"
    if selection.reason in ("preferred", "system_default"):
        return text
    wanted = preference["name"] if preference else "the selected microphone"
    return f"{text}, fallback. Couldn't use {wanted}."


def _ollama_model_status(model_name: str, models: dict[str, bool]) -> tuple[str, bool]:
    """Return the text under the model picker and whether it is a warning."""
    name = model_name.strip()
    usable = {canonical_model_name(key): value for key, value in models.items()}.get(
        canonical_model_name(name)
    )
    if name and usable is None:
        return f"{name} isn't installed on this endpoint.", True
    if name and not usable:
        return f"{name} can't generate text, so it can't clean up dictation.", True
    count = sum(models.values())
    if not count:
        return "No installed models can clean up dictation.", True
    return f"{count} cleanup model{'s' if count != 1 else ''} installed.", False


class _WindowIcon(TypedDict):
    tk: list[tk.PhotoImage]
    native: list[int]
    class_before: list[int | None]


def _apply_window_icon(window: tk.Tk | tk.Toplevel) -> _WindowIcon | None:
    icon_path = get_app_icon_path()
    logo_path = get_logo_path()
    if icon_path is None and logo_path is None:
        return None

    icon_images: list[tk.PhotoImage] = []
    native_icons: list[int] | None = None
    class_icons_before: list[int | None] = []

    def apply_once() -> None:
        nonlocal native_icons

        if icon_path is not None:
            with contextlib.suppress(tk.TclError):
                window.iconbitmap(default=str(icon_path))
            native_icons = _apply_native_window_icon(
                window,
                icon_path,
                native_icons=native_icons,
                class_icons_before=class_icons_before,
            )

        if logo_path is not None:
            if not icon_images:
                with contextlib.suppress(tk.TclError):
                    icon_images.append(tk.PhotoImage(file=str(logo_path)))
            if icon_images:
                with contextlib.suppress(tk.TclError):
                    window.iconphoto(True, icon_images[0])

    apply_once()

    try:
        window.after(250, apply_once)
        window.after(500, apply_once)
        window.after(1000, apply_once)
        window.after(1500, apply_once)
    except tk.TclError:
        pass

    return {
        "tk": icon_images,
        "native": native_icons if native_icons is not None else [],
        "class_before": class_icons_before,
    }


def _class_icon_handles(user32: ctypes.WinDLL, hwnd: int) -> list[int | None] | None:
    """Read the shared class icon handles before temporarily replacing them."""
    get_class_long = getattr(user32, "GetClassLongPtrW", None) or getattr(
        user32, "GetClassLongW", None
    )
    if get_class_long is None:
        return None

    get_class_long.argtypes = [wintypes.HWND, ctypes.c_int]
    get_class_long.restype = ctypes.c_void_p
    return [
        get_class_long(hwnd, _GCLP_HICONSM),
        get_class_long(hwnd, _GCLP_HICON),
    ]


def _apply_native_window_icon(
    window: tk.Misc,
    icon_path: str | Path,
    native_icons: list[int] | None = None,
    class_icons_before: list[int | None] | None = None,
) -> list[int] | None:
    try:
        tk_hwnd = window.winfo_id()
    except tk.TclError:
        return native_icons

    try:
        user32 = ctypes.windll.user32
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND
        hwnd = user32.GetParent(tk_hwnd) or tk_hwnd

        if native_icons is None:
            load_image = user32.LoadImageW
            load_image.argtypes = [
                wintypes.HINSTANCE,
                wintypes.LPCWSTR,
                wintypes.UINT,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            load_image.restype = wintypes.HANDLE

            small_icon = load_image(
                None, str(icon_path), _IMAGE_ICON, 16, 16, _LR_LOADFROMFILE
            )
            big_icon = load_image(
                None, str(icon_path), _IMAGE_ICON, 32, 32, _LR_LOADFROMFILE
            )
            if not small_icon or not big_icon:
                _destroy_native_icons([small_icon, big_icon])
                return None

            native_icons = [small_icon, big_icon]

        small_icon, big_icon = native_icons

        user32.SendMessageW.argtypes = [
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.SendMessageW.restype = wintypes.LPARAM
        user32.SendMessageW(hwnd, _WM_SETICON, _ICON_SMALL, small_icon)
        user32.SendMessageW(hwnd, _WM_SETICON, _ICON_BIG, big_icon)

        if class_icons_before is not None and not class_icons_before:
            previous = _class_icon_handles(user32, hwnd)
            if previous is not None:
                class_icons_before.extend(previous)

        set_class_long = (
            getattr(user32, "SetClassLongPtrW", None) or user32.SetClassLongW
        )
        set_class_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        set_class_long.restype = ctypes.c_void_p
        set_class_long(hwnd, _GCLP_HICONSM, small_icon)
        set_class_long(hwnd, _GCLP_HICON, big_icon)

        return native_icons
    except (AttributeError, OSError, TypeError):
        return native_icons


def _restore_native_window_class_icons(
    window: tk.Misc, class_icons_before: list[int | None] | None
) -> None:
    """Restore shared class icons before releasing a settings window's handles."""
    if not class_icons_before:
        return

    try:
        tk_hwnd = window.winfo_id()
        user32 = ctypes.windll.user32
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND
        hwnd = user32.GetParent(tk_hwnd) or tk_hwnd
        set_class_long = (
            getattr(user32, "SetClassLongPtrW", None) or user32.SetClassLongW
        )
        set_class_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        set_class_long.restype = ctypes.c_void_p
        set_class_long(hwnd, _GCLP_HICONSM, class_icons_before[0])
        set_class_long(hwnd, _GCLP_HICON, class_icons_before[1])
    except (AttributeError, OSError, TypeError, tk.TclError):
        return


def _destroy_native_icons(native_icons: Iterable[int | None] | None) -> None:
    """Release icon handles owned by a closed settings window."""
    if not native_icons:
        return

    try:
        destroy_icon = ctypes.windll.user32.DestroyIcon
        destroy_icon.argtypes = [wintypes.HICON]
        destroy_icon.restype = wintypes.BOOL
        for icon in native_icons:
            if icon:
                destroy_icon(icon)
    except (AttributeError, OSError, TypeError):
        return


def _run_settings_ui(return_focus: bool = False) -> None:
    global _settings_thread

    failure = None
    pending = []
    try:
        _configure_windows_app_identity()
        _configure_customtkinter()
        previous_foreground = _foreground_window() if return_focus else None
        root = ctk.CTk()
        root._murmur_window_icon = _apply_window_icon(root)  # ty: ignore[missing-attribute]
        root.withdraw()
        if previous_foreground:
            _return_foreground(previous_foreground, root)
            # Check again once the main loop runs, in case activation came late
            # or the first hand-back did not take effect.
            root.after(_FOCUS_RECHECK_MS, _return_foreground, previous_foreground, root)
        service = _SettingsWindowService(root)
        overlay = RecordingOverlay(
            root,
            on_cancel=_dispatch_overlay_cancel,
            on_recovery=_overlay_recovery_callback,
            audio_source=_read_overlay_audio,
            recording_limit=lambda: _overlay_recording_limit,
        )

        def process_requests() -> None:
            try:
                while True:
                    try:
                        request = _settings_requests.get_nowait()
                    except queue.Empty:
                        break

                    _process_ui_request(request, service, overlay)
            except Exception as exc:
                diagnostics.warning(
                    "Failed to process settings request.", exception=exc
                )
                messagebox.showerror(
                    _APP_DISPLAY_NAME, f"Failed to open settings: {exc}"
                )
            finally:
                root.after(100, process_requests)

        root.after(0, process_requests)
        root.mainloop()
    except Exception as exc:
        failure = exc
    finally:
        with _settings_thread_lock:
            if _settings_thread is threading.current_thread():
                _settings_thread = None
                pending = _drain_settings_requests()

    if failure is not None:
        # Overlay-only startups fail quietly; dictation must not surface a
        # settings error the user never asked for.
        overlay_pending = any(request != _SHOW_SETTINGS_REQUEST for request in pending)
        if _SHOW_SETTINGS_REQUEST in pending or not (return_focus or overlay_pending):
            _report_settings_ui_failure(failure)
        if return_focus or overlay_pending:
            _report_overlay_unavailable(failure)


def _ensure_settings_ui_thread(return_focus: bool = False) -> None:
    """Start the shared UI thread if needed.

    ``return_focus`` hands focus back after the hidden root starts, for
    background callers such as the overlay; a settings click keeps focus.
    """
    global _settings_thread

    with _settings_thread_lock:
        if _settings_thread is not None and _settings_thread.is_alive():
            return

        _drain_settings_requests()
        _settings_thread = threading.Thread(
            target=_run_settings_ui,
            args=(return_focus,),
            name="MurmurSettingsUI",
            daemon=True,
        )
        _settings_thread.start()


class SettingsWindow:
    """A tabbed customtkinter window for editing murmur configuration."""

    _hotkeys: tuple[HotkeyManager, Callable[[], None]] | None = None
    _remove_capture: Callable[[], None] | None = None

    def __init__(
        self,
        master: ctk.CTk | None = None,
        on_close: Callable[[SettingsWindow], None] | None = None,
    ) -> None:
        self.config = get_config()
        self._hotkeys = _hotkeys
        self._startup_notice = self.config.get_startup_notice()
        self.logger = get_logger()
        self._on_close = on_close
        self._closed = False
        self._owns_root = master is None

        self.root = ctk.CTk() if self._owns_root else ctk.CTkToplevel(master)
        self.root.title(_SETTINGS_TITLE)
        self.root.geometry(_SETTINGS_WINDOW_GEOMETRY)
        self.root.minsize(*_SETTINGS_WINDOW_MIN_SIZE)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.setting_vars = {}
        self.numeric_vars: dict[str, tk.StringVar] = {}
        self._logo_image = None
        self._ollama_test_button = None
        self._ollama_test_in_progress = False
        self._ollama_test_token = None
        self._update_button: ctk.CTkButton | None = None
        self._update_status_label: ctk.CTkLabel | None = None
        self._statistics_results = queue.Queue()
        self._statistics_token = None

        self._window_icon = _apply_window_icon(self.root)

        self._setup_ui()
        self.root.after_idle(lambda: _fit_settings_window(self.root))

    def _setup_ui(self) -> None:
        self.root.grid_columnconfigure(0, weight=1)
        tabs_row = 3
        button_row = tabs_row + 1
        self.root.grid_rowconfigure(tabs_row, weight=1)

        header = ctk.CTkFrame(self.root, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 8))
        header.grid_columnconfigure(1, weight=1)

        logo_path = get_logo_path()
        if logo_path is not None:
            try:
                self._logo_image = ctk.CTkImage(
                    light_image=Image.open(logo_path),
                    dark_image=Image.open(logo_path),
                    size=(36, 36),
                )
                ctk.CTkLabel(header, text="", image=self._logo_image).grid(
                    row=0, column=0, sticky="w", padx=(0, 10)
                )
            except Exception as exc:
                diagnostics.debug("Settings logo unavailable.", exception=exc)
                self._logo_image = None

        ctk.CTkLabel(
            header,
            text=_SETTINGS_TITLE,
            font=ctk.CTkFont(size=24, weight="bold"),
        ).grid(row=0, column=1, sticky="w")
        self._add_update_controls(header)

        if self._startup_notice:
            self._add_startup_notice(row=1)

        self._hotkey_banner = ctk.CTkFrame(
            self.root, fg_color=_NOTICE_FILL, corner_radius=6
        )
        self._hotkey_status = ctk.CTkLabel(
            self._hotkey_banner,
            height=0,
            text_color=_NOTICE_TEXT,
            justify="left",
            wraplength=610,
        )
        self._hotkey_status.grid(row=0, column=0, sticky="w", padx=12, pady=8)
        self._hotkey_detail = ctk.CTkLabel(
            self._hotkey_banner,
            height=0,
            text_color=_NOTICE_ACCENT,
            font=ctk.CTkFont(size=13, slant="italic"),
            justify="left",
            wraplength=610,
        )
        if self._hotkeys:
            self._show_hotkey_status(self.config.hotkey, self._hotkeys[0].active_hotkey)

        self.tabs = ctk.CTkTabview(self.root)
        self.tabs.grid(row=tabs_row, column=0, sticky="nsew", padx=24, pady=8)
        tab_contents = {}
        for tab_name in TAB_ORDER:
            tab = self.tabs.add(tab_name)
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)
            content = ctk.CTkScrollableFrame(
                tab,
                fg_color=("gray86", "gray17"),
            )
            if sys.platform == "win32":
                # CTk scrolls 20 units per wheel notch; no public speed option exists.
                content._parent_canvas.configure(yscrollincrement=3)
            content.grid(row=0, column=0, sticky="nsew")
            content.grid_columnconfigure(0, weight=1)
            tab_contents[tab_name] = content

        self.hotkey_var = tk.StringVar(master=self.root, value=self.config.hotkey)
        self.model_var = tk.StringVar(
            master=self.root,
            value=normalize_value(self.config.model_name, SETTINGS_BY_KEY["model"]),
        )
        self.device_var = tk.StringVar(
            master=self.root,
            value=normalize_value(self.config.device, SETTINGS_BY_KEY["device"]),
        )
        self.lang_var = tk.StringVar(
            master=self.root,
            value=str(self.config.language) if self.config.language else "",
        )
        self.logging_var = tk.BooleanVar(
            master=self.root, value=self.config.enable_logging
        )
        self.diagnostic_logging_var = tk.BooleanVar(
            master=self.root, value=self.config.diagnostic_logging
        )
        self.diagnostic_debug_var = tk.BooleanVar(
            master=self.root, value=self.config.diagnostic_debug
        )
        self.autostart_var = tk.BooleanVar(
            master=self.root, value=self.config.start_with_windows
        )
        self.pause_media_var = tk.BooleanVar(
            master=self.root, value=self.config.pause_media_while_recording
        )
        self.keep_microphone_ready_var = tk.BooleanVar(
            master=self.root, value=self.config.keep_microphone_ready
        )
        self.ollama_enabled_var = tk.BooleanVar(
            master=self.root, value=self.config.ollama_enabled
        )
        self.ollama_endpoint_var = tk.StringVar(
            master=self.root, value=self.config.ollama_endpoint
        )
        self.ollama_model_name_var = tk.StringVar(
            master=self.root, value=self.config.ollama_model_name
        )
        self.ollama_preload_model_var = tk.BooleanVar(
            master=self.root, value=self.config.ollama_preload_model
        )
        self.statistics_var = tk.BooleanVar(
            master=self.root, value=self.config.enable_statistics
        )
        self.setting_vars.update(
            {
                "hotkey": self.hotkey_var,
                "model": self.model_var,
                "language": self.lang_var,
                "enable_logging": self.logging_var,
                "diagnostic_logging": self.diagnostic_logging_var,
                "diagnostic_debug": self.diagnostic_debug_var,
                "enable_statistics": self.statistics_var,
                "start_with_windows": self.autostart_var,
                "pause_media_while_recording": self.pause_media_var,
                "keep_microphone_ready": self.keep_microphone_ready_var,
                "ollama_enabled": self.ollama_enabled_var,
                "ollama_endpoint": self.ollama_endpoint_var,
                "ollama_model_name": self.ollama_model_name_var,
                "ollama_preload_model": self.ollama_preload_model_var,
            }
        )

        general = tab_contents["General"]
        self._add_microphone_row(general, 0)
        self._add_hotkey_row(general, 1)
        self._add_switch(general, 2, "Start with Windows", self.autostart_var)
        self._add_switch(
            general,
            3,
            "Pause media while recording",
            self.pause_media_var,
        )
        self._add_switch(
            general,
            4,
            "Keep microphone ready",
            self.keep_microphone_ready_var,
        )

        vad = tab_contents["VAD"]
        self._add_number_row(vad, 0, SETTINGS_BY_KEY["vad_aggressiveness"])
        self._add_number_row(vad, 1, SETTINGS_BY_KEY["vad_padding_ms"])
        self._add_number_row(vad, 2, SETTINGS_BY_KEY["vad_silence_duration_ms"])

        transcription = tab_contents["Transcription"]
        self._add_select_row(
            transcription,
            0,
            "Whisper model",
            self.model_var,
            ["tiny", "base", "small", "medium", "large"],
        )
        self._add_device_row(transcription, 1)
        self._add_text_row(
            transcription,
            2,
            "Language",
            self.lang_var,
            "Leave blank or enter none for automatic language detection.",
        )
        self._add_number_row(
            transcription,
            3,
            SETTINGS_BY_KEY["max_recording_duration"],
        )

        cleanup = tab_contents["LLM Cleanup"]
        self._add_switch(
            cleanup,
            0,
            "Enable Ollama cleanup",
            self.ollama_enabled_var,
        )
        self._add_text_row(
            cleanup,
            1,
            "Ollama endpoint",
            self.ollama_endpoint_var,
        )
        self._add_ollama_model_row(cleanup, 2)
        self._add_number_row(cleanup, 3, SETTINGS_BY_KEY["ollama_timeout_seconds"])
        self._add_switch(
            cleanup,
            4,
            "Preload Ollama model",
            self.ollama_preload_model_var,
        )
        self._ollama_test_button = ctk.CTkButton(
            cleanup,
            text="Test Ollama Connection",
            command=self._test_ollama_connection,
        )
        self._ollama_test_button.grid(
            row=5, column=0, sticky="w", padx=16, pady=(8, 10)
        )
        if self.config.ollama_enabled:
            self._refresh_ollama_models()

        privacy = tab_contents["Data Privacy"]
        self._add_switch(
            privacy,
            0,
            "Enable training data logging",
            self.logging_var,
            "Stores raw WAV audio and transcript text locally after confirmation.",
        )
        self._add_privacy_actions(
            privacy,
            row=1,
            open_text="Open Training Data Folder",
            open_folder=self._open_training_data_folder,
            delete_text="Delete Training Data",
            delete=self._purge_training_data,
        )

        ctk.CTkFrame(privacy, height=1, fg_color=("gray65", "gray35")).grid(
            row=2, column=0, sticky="ew", padx=16, pady=8
        )
        for row, key in enumerate(("diagnostic_logging", "diagnostic_debug"), start=3):
            setting = SETTINGS_BY_KEY[key]
            self._add_switch(
                privacy,
                row,
                setting.label,
                self.setting_vars[key],
                setting.help_text,
                enabled_by=self.diagnostic_logging_var
                if key == "diagnostic_debug"
                else None,
            )
        self._add_privacy_actions(
            privacy,
            row=5,
            open_text="Open Logs Folder",
            open_folder=self._open_logs_folder,
            delete_text="Delete Diagnostic Logs",
            delete=self._delete_diagnostic_logs,
        )

        self._setup_statistics(tab_contents["Statistics"])

        for tab_name in TAB_ORDER:
            self._add_tab_reset_button(tab_contents[tab_name], tab_name)

        button_bar = ctk.CTkFrame(self.root, fg_color="transparent")
        button_bar.grid(row=button_row, column=0, sticky="ew", padx=24, pady=(8, 20))
        button_bar.grid_columnconfigure(0, weight=1)
        ctk.CTkButton(button_bar, text="Cancel", command=self._close).grid(
            row=0, column=1, padx=(0, 8)
        )
        ctk.CTkButton(button_bar, text="Save", command=self._save).grid(row=0, column=2)

    def _show_hotkey_status(
        self,
        preferred: str,
        active: str | None,
        detail: str = "",
        *,
        busy: bool = False,
    ) -> None:
        if active and active.casefold() == preferred.casefold() and not detail:
            self._hotkey_banner.grid_remove()
            return
        if busy:
            status = f"Using {active}." if active else "Dictation unavailable."
            status += " Click Save when murmur is idle to change Hotkey."
        elif active is None:
            default = SETTINGS_BY_KEY["hotkey"].default
            failed = preferred or "(empty)"
            if preferred.casefold() != default.casefold():
                failed += f" and {default}"
            status = f"Dictation unavailable. Could not register {failed}."
        else:
            status = (
                f"Could not register {preferred or '(empty)'}. Using {active} for now."
            )
        if not busy:
            status += "\nChange Hotkey or click Save to retry."
        self._hotkey_status.configure(text=status)
        if detail:
            self._hotkey_detail.configure(text=detail)
            self._hotkey_detail.grid(row=1, column=0, sticky="w", padx=12, pady=(0, 8))
        else:
            self._hotkey_detail.grid_remove()
        self._hotkey_banner.grid(row=2, column=0, sticky="ew", padx=24, pady=4)

    def _add_startup_notice(self, row: int) -> None:
        notice = self._startup_notice
        if notice is None:
            return
        banner = ctk.CTkFrame(
            self.root,
            fg_color=_NOTICE_FILL,
            border_color=_NOTICE_BORDER,
            border_width=1,
        )
        banner.grid(row=row, column=0, sticky="ew", padx=24, pady=(4, 4))
        # One row: what happened, a short summary, then the actions.
        banner.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            banner,
            text=f"⚠ {notice.title}",
            text_color=_NOTICE_ACCENT,
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=(12, 8), pady=6)
        ctk.CTkLabel(
            banner,
            text=notice.summary,
            text_color=_NOTICE_TEXT,
            anchor="w",
        ).grid(row=0, column=1, sticky="ew", pady=6)
        column = 2
        if notice.has_details:
            ctk.CTkButton(
                banner,
                text="Details",
                command=self._show_startup_notice_details,
                width=0,
                height=24,
                fg_color="transparent",
                hover_color=_NOTICE_HOVER,
                text_color=_NOTICE_ACCENT,
                font=ctk.CTkFont(size=12, underline=True),
            ).grid(row=0, column=column, padx=(8, 4), pady=6)
            column += 1
        ctk.CTkButton(
            banner,
            text="Dismiss",
            command=self._dismiss_startup_notice,
            width=72,
            height=24,
            fg_color="transparent",
            text_color=_NOTICE_ACCENT,
            border_color=_NOTICE_BORDER,
            border_width=1,
            hover_color=_NOTICE_HOVER,
        ).grid(row=0, column=column, padx=(4, 8), pady=6)
        self._startup_notice_banner = banner

    def _show_startup_notice_details(self) -> None:
        """Open a small modal listing each repaired setting."""
        notice = self._startup_notice
        if notice is None:
            return
        dialog = ctk.CTkToplevel(self.root)
        dialog.title(_APP_DISPLAY_NAME)
        icon_path = get_app_icon_path()
        if icon_path is not None:
            # An explicit icon stops CTkToplevel from swapping in its default one.
            with contextlib.suppress(tk.TclError):
                dialog.iconbitmap(str(icon_path))
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            dialog,
            text=f"⚠ {notice.title}",
            text_color=_NOTICE_ACCENT,
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 8))
        row = 1
        if notice.repairs:
            table = ctk.CTkFrame(dialog, fg_color="transparent")
            table.grid(row=row, column=0, sticky="ew", padx=16)
            row += 1
            for column, heading in enumerate(("Setting", "Saved value", "Now")):
                ctk.CTkLabel(table, text=heading, text_color="gray60", anchor="w").grid(
                    row=0, column=column, sticky="w", padx=(0, 18)
                )
            mono = ctk.CTkFont(family="Consolas", size=12)
            for index, repair in enumerate(notice.repairs, start=1):
                ctk.CTkLabel(table, text=repair.label, anchor="w").grid(
                    row=index, column=0, sticky="w", padx=(0, 18), pady=2
                )
                ctk.CTkLabel(table, text=repair.saved, font=mono, anchor="w").grid(
                    row=index, column=1, sticky="w", padx=(0, 18), pady=2
                )
                ctk.CTkLabel(table, text=repair.now, font=mono, anchor="w").grid(
                    row=index, column=2, sticky="w", pady=2
                )
        notes = []
        if notice.restored_defaults:
            notes.append(
                "The saved settings file couldn't be read, so every setting "
                "was restored to its default."
            )
        elif notice.backup_name:
            notes.append("Other settings were kept.")
        if notice.backup_name:
            notes.append(f"Your original file was backed up as {notice.backup_name}.")
        if notes:
            ctk.CTkLabel(
                dialog,
                text="\n".join(notes),
                text_color="gray70",
                anchor="w",
                justify="left",
                wraplength=460,
            ).grid(row=row, column=0, sticky="ew", padx=16, pady=(10, 0))
            row += 1
        buttons = ctk.CTkFrame(dialog, fg_color="transparent")
        buttons.grid(row=row, column=0, sticky="e", padx=16, pady=(14, 14))
        if notice.backup_name and sys.platform == "win32":
            ctk.CTkButton(
                buttons,
                text="Open folder",
                width=100,
                fg_color="transparent",
                border_width=1,
                command=self._open_config_folder,
            ).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkButton(buttons, text="Close", width=80, command=dialog.destroy).grid(
            row=0, column=1
        )
        dialog.after(50, dialog.grab_set)

    def _open_config_folder(self) -> None:
        try:
            os.startfile(self.config.config_dir)
        except OSError as exc:
            messagebox.showerror(_APP_DISPLAY_NAME, f"Could not open folder: {exc}")

    def _dismiss_startup_notice(self) -> None:
        self.config.consume_startup_notice()
        banner = getattr(self, "_startup_notice_banner", None)
        if banner is not None:
            banner.destroy()
            self._startup_notice_banner = None
        self._startup_notice = None

    def _add_tab_reset_button(
        self, parent: ctk.CTkScrollableFrame, tab_name: str
    ) -> None:
        ctk.CTkButton(
            parent,
            text="Reset This Tab",
            command=lambda: self._reset_tab_to_defaults(tab_name),
        ).grid(row=99, column=0, sticky="w", padx=16, pady=(16, 10))

    def _add_hotkey_row(self, parent: ctk.CTkScrollableFrame, row: int) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=16, pady=10)
        frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(frame, text="Hotkey").grid(row=0, column=0, sticky="w")
        self._shortcut_label = ctk.CTkLabel(
            frame, anchor="w", font=ctk.CTkFont(weight="bold"), wraplength=360
        )
        self._shortcut_label.grid(row=0, column=1, sticky="w", padx=16)
        self._change_button = ctk.CTkButton(
            frame, text="Change", width=92, command=self._toggle_capture
        )
        self._change_button.grid(row=0, column=2)
        self._shortcut_hint = ctk.CTkLabel(
            frame, anchor="w", justify="left", wraplength=510
        )
        self._shortcut_hint.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.hotkey_var.trace_add("write", self._show_shortcut)
        self.root.bind("<ButtonPress>", self._cancel_on_click, add="+")
        self.root.bind("<FocusOut>", self._cancel_on_blur, add="+")
        self.root.bind("<Destroy>", self._cancel_on_blur, add="+")
        self._show_shortcut()
        self._poll_shortcut_state()

    def _poll_shortcut_state(self) -> None:
        if self._closed:
            return
        busy = self._shortcut_busy()
        if busy:
            self._end_capture()
        state = "disabled" if busy else "normal"
        if self._change_button.cget("state") != state:
            self._change_button.configure(state=state)
        self.root.after(250, self._poll_shortcut_state)

    def _shortcut_busy(self) -> bool:
        return (
            self._hotkeys is not None
            and self._hotkeys[0].get_state() != HotkeyState.IDLE
        )

    def _show_shortcut(self, *_args: str) -> None:
        value = self.hotkey_var.get()
        self._shortcut_label.configure(text=display_shortcut(value))
        warning = shortcut_warning(value)
        self._shortcut_hint.configure(
            text=warning
            or "Press once to start dictation and again to stop. Applies immediately when saved.",
            text_color=_NOTICE_ACCENT if warning else ("gray35", "gray70"),
        )

    def _cancel_on_click(self, event: tk.Event) -> None:
        # CTk buttons receive clicks on their inner canvas or text label.
        if (
            not str(event.widget).startswith(f"{self._change_button}.")
            and event.widget is not self._change_button
        ):
            self._end_capture()

    def _cancel_on_blur(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self._end_capture()

    def _end_capture(self) -> None:
        if self._remove_capture is None:
            return
        self._remove_capture()
        self._remove_capture = None
        if not self._closed and self._change_button.winfo_exists():
            self._change_button.configure(text="Change")
            self._show_shortcut()

    def _toggle_capture(self) -> None:
        if self._remove_capture:
            self._end_capture()
            return
        if self._shortcut_busy():
            return

        capture = ShortcutCapture()
        events: queue.SimpleQueue[keyboard.KeyboardEvent] = queue.SimpleQueue()
        try:
            remove = _listen_for_shortcut(int(self.root.wm_frame(), 16), events)
        except Exception as exc:
            diagnostics.debug("Shortcut capture unavailable.", exception=exc)
            self._shortcut_hint.configure(
                text="Could not listen for a shortcut. Try again."
            )
            return
        self._remove_capture = remove
        # A dictation may have started just before the hook was installed.
        if self._shortcut_busy():
            self._end_capture()
            return
        self._change_button.configure(text="Cancel")

        def poll() -> None:
            if self._remove_capture is not remove:
                return
            changed = False
            while not events.empty():
                capture.feed(events.get_nowait())
                changed = True
                if capture.cancelled or capture.shortcut:
                    self._end_capture()
                    if capture.shortcut:
                        self.hotkey_var.set(capture.shortcut)
                    return
            if changed:
                show_preview()
            self.root.after(20, poll)

        def show_preview() -> None:
            self._shortcut_label.configure(text=capture.preview)
            self._shortcut_hint.configure(
                text=capture.error or "Press Esc to cancel.",
                text_color=_NOTICE_ACCENT if capture.error else ("gray35", "gray70"),
            )

        show_preview()
        poll()

    def _add_text_row(
        self,
        parent: ctk.CTkScrollableFrame,
        row: int,
        label: str,
        variable: tk.StringVar,
        help_text: str = "",
    ) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=16, pady=10)
        frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(frame, text=label, anchor="w").grid(row=0, column=0, sticky="w")
        ctk.CTkEntry(frame, textvariable=variable).grid(
            row=0,
            column=1,
            sticky="ew",
            padx=(16, 0),
        )
        if help_text:
            ctk.CTkLabel(
                frame,
                text=help_text,
                anchor="w",
                justify="left",
                text_color=("gray35", "gray70"),
                wraplength=520,
            ).grid(row=1, column=1, sticky="ew", padx=(16, 0), pady=(4, 0))

    def _add_ollama_model_row(self, parent: ctk.CTkScrollableFrame, row: int) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=16, pady=10)
        frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(frame, text="Ollama model", anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        # Editable, so a model can still be entered while Ollama is not running.
        self._ollama_model_menu = ctk.CTkComboBox(
            frame, variable=self.ollama_model_name_var, values=[]
        )
        self._ollama_model_menu.grid(row=0, column=1, sticky="ew", padx=(16, 0))
        self._ollama_refresh_button = ctk.CTkButton(
            frame, text="Refresh", width=90, command=self._refresh_ollama_models
        )
        self._ollama_refresh_button.grid(row=0, column=2, padx=(8, 0))
        self._ollama_model_status_label = ctk.CTkLabel(
            frame, text="", anchor="w", justify="left", wraplength=520
        )
        self._ollama_model_status_label.grid(
            row=1, column=1, columnspan=2, sticky="ew", padx=(16, 0), pady=(4, 0)
        )
        self._ollama_models_endpoint: str | None = None
        self._on_ollama_endpoint_changed()
        self.ollama_model_name_var.trace_add("write", self._update_ollama_model_status)
        self.ollama_endpoint_var.trace_add("write", self._on_ollama_endpoint_changed)

    def _show_ollama_model_status(self, text: str, warning: bool = False) -> None:
        self._ollama_model_status_label.configure(
            text=text, text_color=_NOTICE_ACCENT if warning else ("gray35", "gray70")
        )

    def _reset_ollama_models(
        self, endpoint: str | None, load: queue.SimpleQueue | None
    ) -> None:
        """Empty the list and abandon any load other than the given one."""
        self._ollama_models: dict[str, bool] | None = None
        self._ollama_models_endpoint = endpoint
        self._ollama_models_load = load
        self._ollama_model_menu.configure(values=[])
        self._ollama_refresh_button.configure(state="disabled" if load else "normal")

    def _on_ollama_endpoint_changed(self, *_args: str) -> None:
        # Reset This Tab can write the same endpoint, whose list is still valid.
        if self.ollama_endpoint_var.get() != self._ollama_models_endpoint:
            self._reset_ollama_models(endpoint=None, load=None)
            self._show_ollama_model_status("Click Refresh to list installed models.")

    def _update_ollama_model_status(self, *_args: str) -> None:
        if self._ollama_models is not None:
            self._show_ollama_model_status(
                *_ollama_model_status(
                    self.ollama_model_name_var.get(), self._ollama_models
                )
            )

    def _refresh_ollama_models(self) -> None:
        endpoint = self.ollama_endpoint_var.get()
        timeout = self._ollama_timeout()
        results: queue.SimpleQueue[dict[str, bool] | None] = queue.SimpleQueue()
        self._reset_ollama_models(endpoint, load=results)
        self._show_ollama_model_status("Loading models…")

        # Runs off the UI thread, so it must not hold the window or its variables.
        def load() -> None:
            try:
                client = OllamaClient(endpoint.strip(), model_name="", timeout=timeout)
                results.put(client.installed_models())
            except Exception as exc:
                diagnostics.warning("Ollama model list unavailable.", exception=exc)
                results.put(None)

        def poll() -> None:
            if self._closed or self._ollama_models_load is not results:
                return
            try:
                models = results.get_nowait()
            except queue.Empty:
                self.root.after(100, poll)
                return
            self._ollama_refresh_button.configure(state="normal")
            if models is None:
                self._show_ollama_model_status(
                    "Couldn't load models. Check that Ollama is running at this "
                    "endpoint, or type a model name.",
                    warning=True,
                )
                return
            self._ollama_models = models
            self._ollama_model_menu.configure(
                values=sorted(name for name, usable in models.items() if usable)
            )
            self._update_ollama_model_status()

        threading.Thread(target=load, daemon=True).start()
        self.root.after(100, poll)

    def _add_device_row(self, parent: ctk.CTkScrollableFrame, row: int) -> None:
        import torch

        # Only editable devices participate in Reset This Tab.
        cuda_build = torch.backends.cuda.is_built()
        if cuda_build:
            self.setting_vars["device"] = self.device_var
        self._add_select_row(
            parent,
            row,
            "Device",
            self.device_var if cuda_build else None,
            list(SETTINGS_BY_KEY["device"].choices) if cuda_build else ["cpu"],
        )

    def _add_select_row(
        self,
        parent: ctk.CTkScrollableFrame,
        row: int,
        label: str,
        variable: tk.StringVar | None,
        values: list[str],
    ) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=16, pady=10)
        frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(frame, text=label, anchor="w").grid(row=0, column=0, sticky="w")
        state = "disabled" if variable is None else "normal"
        ctk.CTkOptionMenu(frame, variable=variable, values=values, state=state).grid(
            row=0, column=1, sticky="ew", padx=(16, 0)
        )

    def _add_microphone_row(self, parent: ctk.CTkScrollableFrame, row: int) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=16, pady=10)
        frame.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(frame, text="Microphone", anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        controls = ctk.CTkFrame(frame, fg_color="transparent")
        controls.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        controls.grid_columnconfigure(0, weight=1)
        self.microphone_var = tk.StringVar(master=self.root)
        self.microphone_menu = _CenteredOptionMenu(
            controls,
            variable=self.microphone_var,
            values=["System default"],
            command=lambda _value: self._on_microphone_selected(),
        )
        self.microphone_menu.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(
            controls,
            text="Refresh",
            width=90,
            command=lambda: self._refresh_microphones(refresh_backend=True),
        ).grid(row=0, column=1, padx=(8, 0))
        self._microphone_test_running = False
        if _microphone_test is not None:
            self._add_microphone_test(frame, controls, _microphone_test)
        self.microphone_status = ctk.CTkLabel(
            frame,
            text="",
            anchor="w",
            justify="left",
            wraplength=580,
            text_color=("gray35", "gray70"),
        )
        self.microphone_status.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        self._refresh_microphones(self.config.microphone, clear_error=False)
        self.root.after(1000, self._poll_microphone_status)

    def _add_microphone_test(
        self, frame: ctk.CTkFrame, controls: ctk.CTkFrame, test: MicrophoneTest
    ) -> None:
        self._microphone_test = test
        self._meter_ballistics = MeterBallistics()
        self._meter_capturing = False
        self.microphone_test_button = ctk.CTkButton(
            controls,
            text=_MICROPHONE_TEST_TEXT,
            width=130,
            command=self._toggle_microphone_test,
        )
        self.microphone_test_button.grid(row=0, column=2, padx=(8, 0))
        scale_font = tkfont.Font(root=self.root, family="Segoe UI", size=8)
        self.microphone_meter = ctk.CTkCanvas(
            frame,
            height=_METER_BAR_HEIGHT
            + _METER_SCALE_GAP
            + scale_font.metrics("linespace"),
            highlightthickness=0,
            borderwidth=0,
        )
        # Spacing centers the meter between the text lines above and below it.
        self.microphone_meter.grid(row=3, column=0, sticky="ew", pady=(5, 0))
        self._meter_segments = [
            self.microphone_meter.create_rectangle(0, 0, 0, 0, width=0)
            for _ in range(METER_SEGMENTS)
        ]
        self._meter_scale = [
            self.microphone_meter.create_text(
                0, 0, text=str(dbfs), font=scale_font, anchor="n"
            )
            for dbfs in METER_SCALE_DBFS
        ]
        self.microphone_test_status = ctk.CTkLabel(
            frame,
            text="",
            anchor="w",
            justify="left",
            wraplength=580,
            text_color=("gray35", "gray70"),
            height=18,
        )
        self.microphone_test_status.grid(row=4, column=0, sticky="ew", pady=(7, 0))
        # The meter block is taller than other rows; keep it close to the next one.
        frame.grid_configure(pady=(10, 0))
        self.root.after(_METER_POLL_MS, self._poll_microphone_test)

    def _on_microphone_selected(self) -> None:
        self._update_microphone_status()
        if self._microphone_test_running:
            self._start_microphone_test()

    def _toggle_microphone_test(self) -> None:
        if self._microphone_test_running:
            self._microphone_test.stop()
            self._show_microphone_test_stopped("")
        else:
            self._start_microphone_test()

    def _start_microphone_test(self) -> None:
        preference = self._selected_microphone()
        try:
            selection = self._microphone_test.start(preference)
        except Exception as exc:
            diagnostics.warning("Microphone test could not open.", exception=exc)
            self._show_microphone_test_stopped(
                "No microphone could be opened. Check that it is plugged in and "
                "allowed under Windows microphone privacy settings, then Refresh."
            )
            return
        if selection is None:
            # Dictation started first; the poll greys the panel.
            self._show_microphone_test_stopped("")
            return
        self._microphone_test_running = True
        self.microphone_test_button.configure(text="Stop test")
        self.microphone_test_status.configure(
            text=_microphone_test_text(selection, preference)
        )

    def _show_microphone_test_stopped(self, message: str) -> None:
        self._microphone_test_running = False
        self.microphone_test_button.configure(text=_MICROPHONE_TEST_TEXT)
        self.microphone_test_status.configure(text=message)

    def _poll_microphone_test(self) -> None:
        if self._closed:
            return
        reading = self._microphone_test.poll()
        if self._microphone_test_running and not reading.running:
            self._show_microphone_test_stopped(
                "Microphone disconnected." if reading.disconnected else ""
            )
        capturing = self._microphone_test.capture_active()
        if capturing != self._meter_capturing:
            # Reconfiguring redraws the button and drops its hover color.
            self._meter_capturing = capturing
            self.microphone_test_button.configure(
                state="disabled" if capturing else "normal"
            )
        level = self._meter_ballistics.update(reading.peak_dbfs, time.monotonic())
        self._draw_microphone_meter(level, disabled=capturing)
        self.root.after(_METER_POLL_MS, self._poll_microphone_test)

    def _draw_microphone_meter(self, level: float, *, disabled: bool) -> None:
        canvas = self.microphone_meter
        side = 1 if ctk.get_appearance_mode() == "Dark" else 0
        canvas.configure(background=_METER_BACKGROUND[side])
        width = max(canvas.winfo_width(), METER_SEGMENTS * 3)
        gap = 2
        segment = (width - gap * (METER_SEGMENTS - 1)) / METER_SEGMENTS
        lit = 0 if disabled else lit_segments(level)
        for index, item in enumerate(self._meter_segments):
            left = index * (segment + gap)
            canvas.coords(item, left, 0, left + segment, _METER_BAR_HEIGHT)
            if disabled:
                fill = _METER_DISABLED
            elif index < lit:
                fill = _METER_LIT[segment_zone(index)]
            else:
                fill = _METER_UNLIT
            canvas.itemconfigure(item, fill=fill[side])
        step = -METER_FLOOR_DBFS / METER_SEGMENTS
        for dbfs, item in zip(METER_SCALE_DBFS, self._meter_scale, strict=True):
            # Each label sits on the gap where its segment boundary falls.
            boundary = (dbfs - METER_FLOOR_DBFS) / step
            x = min(width, max(0.0, boundary * (segment + gap) - gap / 2))
            anchor = "nw" if x == 0 else "ne" if x == width else "n"
            canvas.coords(item, x, _METER_BAR_HEIGHT + _METER_SCALE_GAP)
            canvas.itemconfigure(item, anchor=anchor, fill=_METER_SCALE_TEXT[side])

    def _poll_microphone_status(self) -> None:
        if self._closed:
            return
        if self._microphone_generation != input_backend.generation:
            self._refresh_microphones(clear_error=False)
        else:
            self._update_microphone_status()
        self.root.after(1000, self._poll_microphone_status)

    def _refresh_microphones(
        self,
        preference: dict[str, str] | EllipsisType | None = ...,
        *,
        clear_error: bool = True,
        refresh_backend: bool = False,
    ) -> None:
        if preference is ... and hasattr(self, "_microphone_choices"):
            preference = self._selected_microphone()
        elif preference is ...:
            preference = self.config.microphone
        refresh_failed = False
        if refresh_backend:
            try:
                input_backend.request_refresh()
            except Exception as exc:
                diagnostics.warning("Microphone refresh failed.", exception=exc)
                refresh_failed = True
                input_status.set_error(f"Microphone refresh failed: {exc}")
        self._microphone_generation = input_backend.generation
        self._microphone_choices: dict[str, dict[str, str] | None] = {
            "System default": None
        }
        try:
            devices = list_input_devices()
        except Exception as exc:
            diagnostics.warning("Microphone list unavailable.", exception=exc)
            devices = []
        duplicate_keys = {
            (device.name, device.hostapi)
            for device in devices
            if sum(
                other.name == device.name and other.hostapi == device.hostapi
                for other in devices
            )
            > 1
        }
        for device in devices:
            if (device.name, device.hostapi) in duplicate_keys:
                continue
            label = device.label
            self._microphone_choices[label] = device.preference
        preference = normalize_value(preference, SETTINGS_BY_KEY["microphone"])
        selected = next(
            (
                label
                for label, value in self._microphone_choices.items()
                if value == preference
            ),
            None,
        )
        if selected is None and preference is not None:
            reason = (
                "ambiguous"
                if (preference["name"], preference["hostapi"]) in duplicate_keys
                else "unavailable"
            )
            selected = f"{preference['name']} ({preference['hostapi']}) ({reason})"
            self._microphone_choices[selected] = preference
        selected = selected or "System default"
        self.microphone_menu.configure(values=list(self._microphone_choices))
        self.microphone_var.set(selected)
        if (
            clear_error
            and not refresh_failed
            and input_status.get_status().active is None
        ):
            input_status.clear_active()
        self._update_microphone_status()

    def _selected_microphone(self) -> dict[str, str] | None:
        return self._microphone_choices.get(self.microphone_var.get())

    def _update_microphone_status(self) -> None:
        preference = normalize_value(
            self.config.microphone, SETTINGS_BY_KEY["microphone"]
        )
        pending = ""
        if self._selected_microphone() != preference:
            pending = f"\nSelected: {self.microphone_var.get()} (save to apply)"
        status = input_status.get_status()
        if status.active is not None:
            using = f"Using: {status.active.device.label}"
            if status.active.reason not in ("preferred", "system_default"):
                using += " (fallback)"
        elif status.error:
            using = f"Microphone error: {status.error}"
        else:
            try:
                selection = resolve_input_device(preference)
                using = f"Will use: {selection.device.label}"
                if selection.reason not in ("preferred", "system_default"):
                    using += " (fallback)"
            except Exception as exc:
                diagnostics.debug("Microphone selection unavailable.", exception=exc)
                using = "No microphone is available."
        self.microphone_status.configure(text=f"{using}{pending}")

    def _add_switch(
        self,
        parent: ctk.CTkScrollableFrame,
        row: int,
        text: str,
        variable: tk.BooleanVar,
        help_text: str = "",
        *,
        enabled_by: tk.BooleanVar | None = None,
    ) -> None:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=16, pady=10)
        frame.grid_columnconfigure(0, weight=1)
        switch = ctk.CTkSwitch(frame, text=text, variable=variable)
        switch.grid(row=0, column=0, sticky="w")
        description = None
        if help_text:
            description = ctk.CTkLabel(
                frame,
                text=help_text,
                anchor="w",
                justify="left",
                text_color=("gray35", "gray70"),
                wraplength=620,
            )
            description.grid(row=1, column=0, sticky="ew", pady=(4, 0))

        if enabled_by is not None:
            button = switch.cget("button_color")
            progress = switch.cget("progress_color")
            muted = switch.cget("text_color_disabled")

            def sync_state(*_args: str) -> None:
                enabled = enabled_by.get()
                switch.configure(
                    state="normal" if enabled else "disabled",
                    button_color=button if enabled else muted,
                    progress_color=progress if enabled else ("gray75", "gray35"),
                )
                if description is not None:
                    description.configure(
                        text_color=("gray35", "gray70") if enabled else muted
                    )

            sync_state()
            trace = enabled_by.trace_add("write", sync_state)
            frame.bind(
                "<Destroy>", lambda _event: enabled_by.trace_remove("write", trace)
            )

    def _add_number_row(
        self, parent: ctk.CTkScrollableFrame, row: int, setting: SettingMetadata
    ) -> None:
        current_value = normalize_value(
            self.config.get(setting.key, setting.default),
            setting,
        )
        entry_var = tk.StringVar(master=self.root, value=str(current_value))
        slider_var = tk.DoubleVar(master=self.root, value=current_value)
        self.numeric_vars[setting.key] = entry_var
        self.setting_vars[setting.key] = entry_var

        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", padx=16, pady=12)
        frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(frame, text=setting.label, anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        value_label = ctk.CTkLabel(frame, text=f"Current: {current_value}")
        value_label.grid(row=0, column=2, sticky="e", padx=(12, 0))

        def on_slider(value: float) -> None:
            rounded_value = normalize_value(value, setting)
            entry_var.set(str(rounded_value))
            value_label.configure(text=f"Current: {rounded_value}")

        assert isinstance(setting.min_value, int)
        assert isinstance(setting.max_value, int)
        slider = ctk.CTkSlider(
            frame,
            from_=setting.min_value,
            to=setting.max_value,
            number_of_steps=_slider_number_of_steps(setting),
            variable=slider_var,
            command=on_slider,
        )
        slider.grid(row=1, column=1, sticky="ew", padx=(16, 12), pady=(6, 0))

        def on_entry_change(*_args: str) -> None:
            try:
                parsed_value = parse_numeric_text(entry_var.get(), setting)
            except NumericSettingError:
                value_label.configure(text="Current: invalid")
                return
            slider_var.set(parsed_value)
            value_label.configure(text=f"Current: {parsed_value}")

        entry_var.trace_add("write", on_entry_change)
        ctk.CTkEntry(frame, textvariable=entry_var, width=88).grid(
            row=1, column=2, sticky="e", pady=(6, 0)
        )
        ctk.CTkLabel(
            frame,
            text=(
                f"Min {setting.min_value:g} | Max {setting.max_value:g} | "
                f"Default {setting.default}"
            ),
            anchor="w",
            text_color=("gray35", "gray70"),
        ).grid(row=2, column=1, sticky="w", padx=(16, 0), pady=(4, 0))
        if setting.help_text:
            ctk.CTkLabel(
                frame,
                text=setting.help_text,
                anchor="w",
                justify="left",
                text_color=("gray35", "gray70"),
                wraplength=520,
            ).grid(
                row=3, column=1, columnspan=2, sticky="ew", padx=(16, 0), pady=(4, 0)
            )

    def _collect_numeric_values(self) -> dict[str, int] | None:
        numeric_values = {}
        for key, variable in getattr(self, "numeric_vars", {}).items():
            setting = SETTINGS_BY_KEY[key]
            try:
                parsed_value = parse_numeric_text(variable.get(), setting)
            except NumericSettingError:
                persisted_value = normalize_value(
                    self.config.get(setting.key, setting.default),
                    setting,
                )
                variable.set(str(persisted_value))
                messagebox.showerror(
                    _APP_DISPLAY_NAME,
                    f"Please enter a number for {setting.label}.",
                    parent=self.root,
                )
                return None
            variable.set(str(parsed_value))
            numeric_values[key] = parsed_value
        return numeric_values

    def _reset_tab_to_defaults(self, tab_name: str) -> None:
        for setting in settings_for_tab(tab_name):
            if setting.key == "microphone":
                self._refresh_microphones(None)
                continue
            variable = self.setting_vars.get(setting.key)
            if variable is None:
                continue

            default_value = normalize_value(setting.default, setting)
            if setting.value_type == "optional_str" and default_value is None:
                default_value = ""
            variable.set(
                default_value if setting.value_type == "bool" else str(default_value)
            )

    def _read_config_value(self, key: str) -> object:
        if hasattr(self.config, "get"):
            return self.config.get(key, SETTINGS_BY_KEY[key].default)
        return getattr(self.config, key, SETTINGS_BY_KEY[key].default)

    def _changed_restart_settings(self, updated_values: dict[str, object]) -> list[str]:
        changed_restart_settings = []
        for key, new_value in updated_values.items():
            setting = SETTINGS_BY_KEY.get(key)
            if setting is None or not setting.restart_required:
                continue
            old_value = _restart_compare_value(self._read_config_value(key), setting)
            if old_value != _restart_compare_value(new_value, setting):
                changed_restart_settings.append(setting.label)
        return changed_restart_settings

    def _set_ollama_test_button_busy(self, busy: bool) -> None:
        button = getattr(self, "_ollama_test_button", None)
        if button is None:
            return

        button.configure(
            state="disabled" if busy else "normal",
            text="Testing…" if busy else "Test Ollama Connection",
        )

    def _finish_ollama_connection_test(self, result: OllamaConnectionCheck) -> None:
        self._set_ollama_test_button_busy(False)
        if result.ok:
            messagebox.showinfo(_APP_DISPLAY_NAME, result.message, parent=self.root)
        else:
            messagebox.showerror(_APP_DISPLAY_NAME, result.message, parent=self.root)

    def _poll_ollama_connection_test_result(self) -> None:
        if not self._ollama_test_in_progress:
            return

        try:
            while True:
                window_ref, token, result = _ollama_connection_test_results.get_nowait()
                # The service permits only one settings window. If that changes,
                # use a per-window queue instead of discarding unmatched results.
                if window_ref() is not self or token != self._ollama_test_token:
                    continue

                self._ollama_test_in_progress = False
                self._ollama_test_token = None
                self._finish_ollama_connection_test(result)
                return
        except queue.Empty:
            pass

        with contextlib.suppress(tk.TclError):
            self.root.after(100, self._poll_ollama_connection_test_result)

    def _ollama_timeout(self) -> float:
        """Return the timeout being edited, or the default while it is invalid."""
        setting = SETTINGS_BY_KEY["ollama_timeout_seconds"]
        try:
            return parse_numeric_text(
                self.numeric_vars["ollama_timeout_seconds"].get(), setting
            )
        except (KeyError, NumericSettingError):
            return setting.default

    def _test_ollama_connection(self) -> None:
        configured_timeout = self._ollama_timeout()
        endpoint = self.ollama_endpoint_var.get()
        model_name = self.ollama_model_name_var.get()
        self._ollama_test_in_progress = True
        self._ollama_test_token = object()
        self._set_ollama_test_button_busy(True)
        self.root.after(100, self._poll_ollama_connection_test_result)

        test_window_ref = weakref.ref(self)
        test_token = self._ollama_test_token

        def run() -> None:
            result = check_ollama_connection(
                endpoint=endpoint,
                model_name=model_name,
                timeout=configured_timeout,
            )
            _ollama_connection_test_results.put((test_window_ref, test_token, result))

        threading.Thread(target=run, daemon=True).start()

    def _add_update_controls(self, header: ctk.CTkFrame) -> None:
        """Show update status, the running version, and a manual update check on one row."""
        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.grid(row=0, column=2, sticky="e")
        self._update_status_label = ctk.CTkLabel(
            controls, text="", font=ctk.CTkFont(size=12), text_color="gray"
        )
        self._update_status_label.grid(row=0, column=0, padx=(0, 10))
        version = get_build_info().get("app_version")
        if version:
            ctk.CTkLabel(controls, text=f"v{version} ·").grid(
                row=0, column=1, padx=(0, 6)
            )
        self._update_button = ctk.CTkButton(
            controls, text=_UPDATE_BUTTON_TEXT, command=self._check_for_updates
        )
        self._update_button.grid(row=0, column=2)
        self._render_update_state()

    def _check_for_updates(self) -> None:
        updater.start_check(
            lambda message, exc: diagnostics.warning(message, exception=exc)
        )
        self._render_update_state()

    def _render_update_state(self) -> None:
        """Mirror the updater state, polling while a check is in progress."""
        if (
            getattr(self, "_closed", False)
            or self._update_button is None
            or self._update_status_label is None
        ):
            return
        state = updater.get_state()
        enabled, status = _update_view(state)
        self._update_button.configure(state="normal" if enabled else "disabled")
        self._update_status_label.configure(text=status)
        if state is updater.UpdateState.CHECKING:
            with contextlib.suppress(tk.TclError):
                self.root.after(250, self._render_update_state)

    def _setup_statistics(self, parent: ctk.CTkScrollableFrame) -> None:
        self._add_switch(
            parent,
            0,
            "Collect local statistics",
            self.statistics_var,
            "Counts and timings only, stored on this PC. No audio or dictated text.",
        )
        actions = ctk.CTkFrame(parent, fg_color="transparent")
        actions.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 4))
        actions.grid_columnconfigure(2, weight=1)
        refresh = ctk.CTkButton(
            actions, text="Refresh", width=96, command=self._refresh_statistics
        )
        refresh.grid(row=0, column=0, padx=(0, 8))
        export = ctk.CTkButton(
            actions,
            text="Export CSV",
            width=96,
            command=self._export_statistics,
            **_OUTLINE_BUTTON,
        )
        export.grid(row=0, column=1)
        delete = ctk.CTkButton(
            actions,
            text="Delete Session History",
            command=self._delete_statistics,
            **_DANGER_BUTTON,
        )
        delete.grid(row=0, column=2, sticky="e")
        self._statistics_buttons = [refresh, export, delete]
        self._statistics_status = ctk.CTkLabel(
            parent,
            text="",
            anchor="w",
            justify="left",
            text_color=MUTED_TEXT,
            wraplength=620,
        )
        self._statistics_status.grid(row=2, column=0, sticky="ew", padx=16)
        self._statistics_body = ctk.CTkFrame(parent, fg_color="transparent")
        self._statistics_body.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 8))
        self._statistics_body.grid_columnconfigure(0, weight=1)
        self.root.after(0, self._refresh_statistics)

    def _statistics_request(
        self, operation: Literal["summary", "clear", "export"], path: str | None = None
    ) -> None:
        if getattr(self, "_closed", False) or self._statistics_token is not None:
            return
        token = threading.Event()
        self._statistics_token = token
        results = self._statistics_results
        self._statistics_status.configure(text="Statistics busy. Working...")
        for button in self._statistics_buttons:
            button.configure(state="disabled")

        def work() -> None:
            try:
                service = get_usage_stats()
                if operation == "summary":
                    result = service.summary().result()
                elif operation == "clear":
                    result = service.clear().result()
                else:
                    if path is None:
                        raise ValueError("Statistics export requires a file path")
                    rows = service.export_rows().result()
                    result = len(rows)
                    if rows and not token.is_set():
                        write_statistics_csv(path, rows)
                results.put((token, operation, result, None))
            except Exception as exc:
                diagnostics.warning("Statistics operation failed.", exception=exc)
                results.put((token, operation, None, exc))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(100, self._poll_statistics_result)

    def _poll_statistics_result(self) -> None:
        if getattr(self, "_closed", False):
            return
        while True:
            try:
                token, operation, result, error = self._statistics_results.get_nowait()
            except queue.Empty:
                break
            if token is not self._statistics_token or token.is_set():
                continue
            self._statistics_token = None
            for button in self._statistics_buttons:
                button.configure(state="normal")
            if error is not None:
                text = (
                    "Statistics busy. Try again."
                    if isinstance(error, StatisticsBusyError)
                    else "Statistics storage unavailable or operation failed. Try again."
                )
                self._statistics_status.configure(text=text)
                if operation != "summary":
                    messagebox.showerror(_APP_DISPLAY_NAME, text, parent=self.root)
            elif operation == "summary":
                self._statistics_status.configure(text="")
                render_statistics(self._statistics_body, build_statistics_view(result))
            elif operation == "clear":
                messagebox.showinfo(
                    _APP_DISPLAY_NAME, "Session history deleted.", parent=self.root
                )
                self._refresh_statistics()
                return
            else:
                self._statistics_status.configure(
                    text="Export finished. Refresh to view history."
                )
                messagebox.showinfo(
                    _APP_DISPLAY_NAME,
                    f"Exported {result} session(s)."
                    if result
                    else "No statistics history to export. No file was written.",
                    parent=self.root,
                )
        if self._statistics_token is not None:
            self.root.after(100, self._poll_statistics_result)

    def _refresh_statistics(self) -> None:
        self._statistics_request("summary")

    def _export_statistics(self) -> None:
        if self._statistics_token is not None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export Statistics",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="murmur-statistics.csv",
        )
        if path:
            self._statistics_request("export", path)

    def _delete_statistics(self) -> None:
        if self._statistics_token is not None:
            return
        if messagebox.askyesno(
            "Delete Session History",
            "Permanently delete all dictation session history?\n"
            "This cannot be undone.\n\n"
            "Removes:\n"
            "  •  Every recorded session\n"
            "  •  Stage timings and issue counts\n\n"
            "Keeps:\n"
            "  •  App versions Murmur has run (no times or session details)\n"
            "  •  Exported CSV files\n"
            "  •  Training data\n\n"
            "Sessions still in progress will not bring deleted history back.",
            parent=self.root,
            icon="warning",
            default="no",
        ):
            self._statistics_request("clear")

    def _add_privacy_actions(
        self,
        parent: ctk.CTkScrollableFrame,
        *,
        row: int,
        open_text: str,
        open_folder: Callable[[], None],
        delete_text: str,
        delete: Callable[[], None],
    ) -> None:
        actions = ctk.CTkFrame(parent, fg_color="transparent")
        actions.grid(row=row, column=0, sticky="w", padx=16, pady=(4, 10))
        ctk.CTkButton(actions, text=open_text, command=open_folder, width=180).grid(
            row=0, column=0, padx=(0, 8)
        )
        ctk.CTkButton(
            actions, text=delete_text, command=delete, width=150, **_DANGER_BUTTON
        ).grid(row=0, column=1)

    def _open_training_data_folder(self) -> None:
        self._open_folder(get_training_data_dir, "training data")

    def _open_logs_folder(self) -> None:
        self._open_folder(diagnostics.log_directory, "diagnostic logs")

    def _open_folder(self, get_folder: Callable[[], Path], name: str) -> None:
        try:
            folder = get_folder()
            folder.mkdir(parents=True, exist_ok=True)
            os.startfile(folder)
        except OSError:
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                f"Could not open the {name} folder.",
                parent=self.root,
            )

    def _delete_diagnostic_logs(self) -> None:
        if not messagebox.askyesno(
            _APP_DISPLAY_NAME,
            "Permanently delete all diagnostic logs?\n\n"
            "If diagnostic logging is enabled, new logs will still be created.",
            parent=self.root,
        ):
            return
        try:
            diagnostics.delete_logs()
        except OSError:
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                "Could not delete all diagnostic logs.",
                parent=self.root,
            )
            return
        messagebox.showinfo(
            _APP_DISPLAY_NAME, "Diagnostic logs cleared.", parent=self.root
        )

    def _purge_training_data(self) -> None:
        summary = self.logger.get_storage_summary()
        if summary.file_count == 0:
            messagebox.showinfo(
                _APP_DISPLAY_NAME,
                "No logged training data was found.",
                parent=self.root,
            )
            return

        if not messagebox.askyesno(
            "Delete training data",
            (
                "Delete all stored WAV files and transcription logs from the local "
                f"training data folder?\n\nFiles: {summary.file_count}\n"
                f"Approximate size: {_format_bytes(summary.total_bytes)}"
            ),
            parent=self.root,
        ):
            return

        try:
            removed_files = self.logger.purge_all()
        except Exception as exc:
            diagnostics.warning("Failed to delete training data.", exception=exc)
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                f"Failed to delete training data: {exc}",
                parent=self.root,
            )
            return

        if removed_files:
            messagebox.showinfo(
                _APP_DISPLAY_NAME,
                f"Deleted {removed_files} training file(s) from {get_training_data_dir()}.",
                parent=self.root,
            )
        else:
            messagebox.showinfo(
                _APP_DISPLAY_NAME,
                "No logged training data was found.",
                parent=self.root,
            )

    def _save(self) -> None:
        updated_values = self._collect_settings()
        if updated_values is None:
            return
        new_logging = updated_values["enable_logging"]
        if not self._confirm_logging_change(new_logging):
            return

        restart_settings = self._changed_restart_settings(updated_values)
        if self.config.enable_logging != new_logging:
            updated_values["logging_consent_updated_at"] = (
                datetime.now().astimezone().isoformat()
            )
            updated_values["logging_consent_source"] = "settings"

        hotkey_result = "saved"
        if self._hotkeys:
            manager, on_change = self._hotkeys
            preferred = updated_values["hotkey"]

            def save(include_hotkey: bool) -> bool:
                if not include_hotkey:
                    updated_values.pop("hotkey")
                return self._apply_settings(updated_values)

            hotkey_result = manager.apply_hotkey(preferred, save)
            on_change()
            if hotkey_result == "unsaved":
                self._show_hotkey_status(self.config.hotkey, manager.active_hotkey)
                return
            if hotkey_result != "saved":
                detail = "Hotkey preference unchanged. Other settings saved."
                if restart_settings:
                    detail += " Restart murmur to apply: " + ", ".join(restart_settings)
                self._show_hotkey_status(
                    preferred,
                    manager.active_hotkey,
                    detail,
                    busy=hotkey_result == "busy",
                )
        elif not self._apply_settings(updated_values):
            return

        diagnostics.configure(
            enabled=updated_values["diagnostic_logging"],
            debug=updated_values["diagnostic_debug"],
        )
        if "enable_statistics" in updated_values:
            try:
                get_usage_stats().set_enabled(updated_values["enable_statistics"])
            except Exception as exc:
                diagnostics.warning(
                    "Failed to update statistics collection.", exception=exc
                )
                messagebox.showwarning(
                    _APP_DISPLAY_NAME,
                    "Settings saved, but statistics collection could not be updated. "
                    "Restart murmur to apply this setting.",
                    parent=self.root,
                )

        self.logger.set_enabled(new_logging)

        if hotkey_result != "saved":
            return

        if restart_settings:
            messagebox.showinfo(
                _APP_DISPLAY_NAME,
                "Settings saved. Restart murmur for these changes to fully apply: "
                + ", ".join(restart_settings),
                parent=self.root,
            )
        else:
            messagebox.showinfo(
                _APP_DISPLAY_NAME,
                "Settings saved.",
                parent=self.root,
            )
        self._close()

    def _collect_settings(self) -> dict[str, Any] | None:
        """Return validated form values, or None after showing the first error."""
        new_hotkey = self.hotkey_var.get().strip()
        if not self._hotkeys and not is_hotkey_valid(new_hotkey):
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                "Please enter a valid hotkey before saving settings.",
                parent=self.root,
            )
            return None

        lang = normalize_value(
            self.lang_var.get(),
            SETTINGS_BY_KEY["language"],
        )
        if lang is not None and not _is_whisper_language(lang):
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                "Please enter a valid Whisper language code or name for Language.",
                parent=self.root,
            )
            return None

        numeric_values = self._collect_numeric_values()
        if numeric_values is None:
            return None

        new_ollama_enabled = self.ollama_enabled_var.get()
        new_ollama_endpoint = self.ollama_endpoint_var.get().strip()
        new_ollama_model_name = self.ollama_model_name_var.get().strip()
        if new_ollama_enabled and (
            not new_ollama_endpoint or not new_ollama_model_name
        ):
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                "Please enter an Ollama endpoint and model before enabling cleanup.",
                parent=self.root,
            )
            return None

        updated_values: dict[str, Any] = {
            "hotkey": new_hotkey,
            "model": normalize_value(self.model_var.get(), SETTINGS_BY_KEY["model"]),
            "device": normalize_value(self.device_var.get(), SETTINGS_BY_KEY["device"]),
            "microphone": self._selected_microphone()
            if hasattr(self, "_microphone_choices")
            else self.config.get("microphone"),
            "language": lang,
            "enable_logging": self.logging_var.get(),
            "diagnostic_logging": self.diagnostic_logging_var.get(),
            "diagnostic_debug": self.diagnostic_debug_var.get(),
            "start_with_windows": self.autostart_var.get(),
            "pause_media_while_recording": self.pause_media_var.get(),
            "keep_microphone_ready": self.keep_microphone_ready_var.get(),
            "ollama_enabled": new_ollama_enabled,
            "ollama_endpoint": new_ollama_endpoint,
            "ollama_model_name": new_ollama_model_name,
            "ollama_preload_model": self.ollama_preload_model_var.get(),
        }
        updated_values.update(numeric_values)
        statistics_var = getattr(self, "statistics_var", None)
        if statistics_var is not None:
            updated_values["enable_statistics"] = statistics_var.get()
        return updated_values

    def _confirm_logging_change(self, new_logging: bool) -> bool:
        """Ask before turning on training data logging; False cancels the save.

        This runs after validation so a form error never asks for consent twice.
        """
        if not new_logging or self.config.enable_logging:
            return True
        confirmed = messagebox.askyesno(
            "Enable training data logging",
            "Enabling this stores raw WAV audio and transcript text locally under the training data folder. Do you want to enable it?",
            parent=self.root,
        )
        if not confirmed:
            self.logging_var.set(False)
        return confirmed

    def _apply_settings(self, updated_values: dict[str, object]) -> bool:
        """Write autostart, then config, rolling autostart back if config fails.

        Returns False after showing an error, with settings left unsaved.
        """
        new_autostart = updated_values["start_with_windows"]
        assert isinstance(new_autostart, bool)
        try:
            previous_autostart = is_autostart_enabled()
        except OSError as exc:
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                f"Settings were not saved. Could not check Start with Windows: {exc}",
                parent=self.root,
            )
            return False

        # Reconcile even an unchanged choice, including stale disabled entries.
        autostart_needs_write = new_autostart or previous_autostart
        try:
            if autostart_needs_write:
                set_autostart(new_autostart)
        except OSError as exc:
            self.autostart_var.set(previous_autostart)
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                f"Settings were not saved. Could not update Start with Windows: {exc}. "
                "The switch now shows the current Windows startup state.",
                parent=self.root,
            )
            return False

        try:
            self.config.update(updated_values)
        except ConfigError as exc:
            rollback_error = ""
            try:
                if autostart_needs_write:
                    set_autostart(previous_autostart)
                self.autostart_var.set(previous_autostart)
            except OSError as rollback_exc:
                rollback_error = (
                    " Start with Windows could not be restored and still reflects "
                    f"your requested choice: {rollback_exc}. Retry saving settings."
                )
            messagebox.showerror(
                _APP_DISPLAY_NAME,
                f"Failed to save settings: {exc}.{rollback_error}",
                parent=self.root,
            )
            return False
        return True

    def is_open(self) -> bool:
        try:
            return bool(self.root.winfo_exists()) and not self._closed
        except tk.TclError:
            return False

    def focus(self) -> None:
        if not self.is_open():
            return

        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def _close(self) -> None:
        if getattr(self, "_closed", False):
            return

        self._closed = True
        self._end_capture()
        if getattr(self, "_microphone_test_running", False):
            self._microphone_test.stop()
        statistics_token = getattr(self, "_statistics_token", None)
        if statistics_token is not None:
            statistics_token.set()
        self._statistics_token = None
        window_icon = getattr(self, "_window_icon", None)
        try:
            if window_icon is not None:
                _restore_native_window_class_icons(
                    self.root, window_icon.get("class_before")
                )
            self.root.destroy()
        finally:
            try:
                if window_icon is not None:
                    _destroy_native_icons(window_icon.get("native"))
                self._window_icon = None
            finally:
                on_close = getattr(self, "_on_close", None)
                if on_close is not None:
                    on_close(self)

    def show(self) -> None:
        self.focus()
        if self._owns_root:
            self.root.mainloop()


def show_settings() -> None:
    """Request the settings window from the persistent CustomTk UI thread."""
    _ensure_settings_ui_thread()
    _settings_requests.put(_SHOW_SETTINGS_REQUEST)


def request_overlay_state(
    state: str, session: int | None = None, message: str = ""
) -> None:
    """Queue a recording overlay state without blocking the caller.

    Safe to call from any thread. Failures stay inside the overlay so capture
    and finalization continue unaffected.
    """
    if _overlay_unavailable:
        return
    try:
        _ensure_settings_ui_thread(return_focus=True)
        _settings_requests.put((_OVERLAY_REQUEST, state, session, message))
    except Exception as exc:
        _report_overlay_unavailable(exc)


def close_overlay() -> None:
    """Hide and release the overlay window if the UI thread is running."""
    with _settings_thread_lock:
        if _settings_thread is None or not _settings_thread.is_alive():
            return
        _settings_requests.put(_CLOSE_OVERLAY_REQUEST)
