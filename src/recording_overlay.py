"""
Passive on-screen recording status overlay for murmur.

Everything here runs on the shared CustomTkinter UI thread owned by
``settings_gui``. The overlay reflects session state, recording time, and
microphone loudness. It reads recent audio from memory only to size the recording
bars, never stores or logs it, never reads transcript text, and never takes
focus. The pill accepts cancellation and clipboard recovery actions.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import sys
import time
import tkinter as tk
from ctypes import wintypes
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageTk

from . import diagnostics

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

HIDDEN = "hidden"
RECORDING = "recording"
PROCESSING = "processing"
RECOVERY = "recovery"
SUCCESS = "success"
ERROR = "error"
# An amber message outside dictation, such as a startup warning.
NOTICE = "notice"
CANCELLED = "cancelled"
CANCELLED_DONE = "cancelled_done"
CANCELLED_HIDE_MS = 1000

SUCCESS_MESSAGE = "Copied to clipboard"
RECOVERY_FAILED = "Couldn't copy"
RECOVERY_RETRY_FAILED = "Retry failed"
RECOVERY_EXPIRES = "Expires soon"
_RECOVERY_MESSAGES = (RECOVERY_FAILED, RECOVERY_RETRY_FAILED, RECOVERY_EXPIRES)
PROCESSING_TRANSCRIBING = "Transcribing"
PROCESSING_CLEANING_UP = "Cleaning up"
_PROCESSING_MESSAGES = (PROCESSING_TRANSCRIBING, PROCESSING_CLEANING_UP)
# The recording timer turns into a countdown this many seconds before the limit.
COUNTDOWN_SECONDS = 15
# Digits share one width, so these are the widest timer and countdown texts.
_TIMER_WIDTH_LABELS = ("00:00", f"{COUNTDOWN_SECONDS}s")
SUCCESS_HIDE_MS = 2000
ERROR_HIDE_MS = 3000
NOTICE_HIDE_MS = 5000
ANIMATION_FRAME_MS = 40

# One bar per 100 ms recorder block, so the pill shows about two seconds.
HISTORY_BARS = 20
# Loudness drawn as a dot and as a full-height bar, in dB relative to full scale.
_LEVEL_FLOOR_DB = -60.0
_LEVEL_TOP_DB = -25.0
_LEVEL_RANGE_DB = _LEVEL_TOP_DB - _LEVEL_FLOOR_DB

# A session's stages only move forward, so a late request cannot rewind it.
_SESSION_STAGES = {
    RECORDING: 0,
    PROCESSING: 1,
    RECOVERY: 2,
    SUCCESS: 3,
    ERROR: 3,
    NOTICE: 3,
    CANCELLED: 4,
    CANCELLED_DONE: 5,
}
_ANIMATED_STATES = frozenset({RECORDING, PROCESSING})
_Action = Literal["Cancel dictation", "Retry copy", "Discard transcription"]

_TRANSPARENT_KEY = "#010203"
_PILL_COLOR = "#1c1c1e"
_ICON_COLOR = "#ffffff"
_TRACK_COLOR = "#4a4a4d"
_SUCCESS_COLOR = "#4ade80"
_ERROR_COLOR = "#fbbf24"

# Logical pixels at 96 DPI; scaled by the display DPI at draw time.
_PILL_HEIGHT = 36
_RECORDING_PILL_WIDTH = 170
# Waveform center measured from the left of a timer-less recording pill.
_WAVEFORM_CENTER = 67
# The divider sits this far from the right edge, leaving room for the X.
_CANCEL_WIDTH = 38
_ACTION_WIDTH = 36
_BOTTOM_MARGIN = 16
_TEXT_PADDING = 14
_TEXT_ICON_SIZE = 16
_TEXT_ICON_GAP = 8
_FONT_PIXELS = 13.5
# Shapes are drawn this many times larger, then reduced to smooth their edges.
_SUPERSAMPLE = 4

_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_SW_HIDE = 0
_SPI_GETWORKAREA = 0x0030
_ULW_ALPHA = 0x00000002
_AC_SRC_ALPHA = 1


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = (
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    )


class _BlendFunction(ctypes.Structure):
    _fields_ = (
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    )


class RecordingOverlay:
    """Apply overlay state requests in order and own the overlay's timers.

    ``master`` is the Tk root that schedules timers. The window is created on
    the first visible request, so an unused overlay costs nothing. Any UI error
    disables the overlay for the rest of the process after one diagnostic.
    """

    def __init__(
        self,
        master: tk.Misc,
        view_factory: Callable[[tk.Misc], OverlayWindow] | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_cancel: Callable[[int | None], None] | None = None,
        audio_source: Callable[[int], list[np.ndarray]] | None = None,
        on_recovery: Callable[[int, bool], None] | None = None,
        recording_limit: Callable[[], float | None] | None = None,
    ) -> None:
        self._master = master
        self._view_factory = view_factory or OverlayWindow
        self._clock = clock
        self._view: OverlayWindow | None = None
        self._failed = False
        self.state = HIDDEN
        self._session: int | None = None
        self._stage = -1
        self._message = ""
        self._started_at = 0.0
        self._frame_job: str | None = None
        self._hide_job: str | None = None
        self._on_cancel = on_cancel
        self._on_recovery = on_recovery
        self._audio_source = audio_source
        self._recording_limit = recording_limit
        self._cancelled_at: float | None = None

    def cancel(self) -> None:
        """Dispatch cancellation for the displayed session only."""
        if self.state in _ANIMATED_STATES and self._on_cancel is not None:
            try:
                self._on_cancel(self._session)
            except Exception as exc:
                diagnostics.warning("Overlay cancellation failed.", exception=exc)

    def recover(self, retry: bool) -> None:
        """Retry or discard only the session displayed for recovery."""
        if self.state != RECOVERY or self._session is None or self._on_recovery is None:
            return
        try:
            self._on_recovery(self._session, retry)
        except Exception as exc:
            diagnostics.warning("Clipboard recovery action failed.", exception=exc)

    def request(
        self, state: str, session: int | None = None, message: str = ""
    ) -> bool:
        """Show ``state`` for ``session`` unless a newer session or stage owns the overlay.

        ``HIDDEN`` without a session always applies. Returns whether the request was applied.
        """
        if self._failed:
            return False
        try:
            return self._apply(state, session, message)
        except Exception as exc:
            self._fail(exc)
            return False

    def close(self) -> None:
        """Hide the overlay and release its window."""
        with contextlib.suppress(Exception):
            self._cancel_jobs()
        view, self._view = self._view, None
        self.state = HIDDEN
        if view is not None:
            with contextlib.suppress(Exception):
                view.destroy()

    def _apply(self, state: str, session: int | None, message: str) -> bool:
        if state == HIDDEN:
            if session is not None and session != self._session:
                return False
            self._cancel_jobs()
            self._hide()
            return True

        stage = _SESSION_STAGES.get(state)
        if stage is None:
            return False
        if self._session is not None and session is not None:
            if session < self._session:
                return False
            if session == self._session and stage < self._stage:
                return False

        if session != self._session:
            self._cancelled_at = None
        # A new label in the same state keeps the timer and spinner running.
        if state != self.state or session != self._session:
            self._started_at = self._clock()
        self._cancel_jobs()
        self._ensure_view()
        self._session = session
        self._stage = stage
        self.state = state
        self._message = (
            "Cancelled"
            if state in {CANCELLED, CANCELLED_DONE}
            else message or SUCCESS_MESSAGE
            if state == SUCCESS
            else message
        )
        if state in {CANCELLED, CANCELLED_DONE} and self._cancelled_at is None:
            self._cancelled_at = self._started_at
        self._render()

        if state in _ANIMATED_STATES:
            self._frame_job = self._master.after(ANIMATION_FRAME_MS, self._on_frame)
        elif state == CANCELLED_DONE:
            assert self._cancelled_at is not None
            elapsed = self._clock() - self._cancelled_at
            remaining = max(0, CANCELLED_HIDE_MS - round(elapsed * 1000))
            self._hide_job = self._master.after(remaining, self._on_hide_timeout)
        elif state not in {CANCELLED, RECOVERY}:
            delay = {SUCCESS: SUCCESS_HIDE_MS, NOTICE: NOTICE_HIDE_MS}.get(
                state, ERROR_HIDE_MS
            )
            self._hide_job = self._master.after(delay, self._on_hide_timeout)
        return True

    def _ensure_view(self) -> None:
        """Create the window on the first visible request."""
        if self._view is not None:
            return
        self._view = self._view_factory(self._master)
        if hasattr(self._view, "set_cancel_callback"):
            self._view.set_cancel_callback(self.cancel)
        if self._on_recovery is not None:
            self._view.set_recovery_callback(self.recover)

    def _render(self) -> None:
        assert self._view is not None
        elapsed = self._clock() - self._started_at
        if self.state == RECORDING:
            message = recording_timer_text(elapsed, self._read_limit())
            levels = self._read_levels()
        else:
            message, levels = self._message, []
        self._view.show(self.state, message, elapsed, levels)

    def _read_limit(self) -> float | None:
        """Return the recording limit, or None to show only the timer."""
        if self._recording_limit is None:
            return None
        try:
            return self._recording_limit()
        except Exception as exc:
            self._recording_limit = None
            diagnostics.warning("Overlay recording limit unavailable.", exception=exc)
            return None

    def _read_levels(self) -> list[float]:
        """Return recent loudness, or nothing (a row of dots) if it is unreadable."""
        if self._audio_source is None:
            return []
        try:
            return [audio_level(block) for block in self._audio_source(HISTORY_BARS)]
        except Exception as exc:
            self._audio_source = None
            diagnostics.warning("Overlay audio levels unavailable.", exception=exc)
            return []

    def _hide(self) -> None:
        self.state = HIDDEN
        if self._view is not None:
            self._view.hide()

    def _on_frame(self) -> None:
        self._frame_job = None
        if self._failed or self.state not in _ANIMATED_STATES:
            return
        try:
            self._render()
            self._frame_job = self._master.after(ANIMATION_FRAME_MS, self._on_frame)
        except Exception as exc:
            self._fail(exc)

    def _on_hide_timeout(self) -> None:
        self._hide_job = None
        if self._failed:
            return
        try:
            self._hide()
        except Exception as exc:
            self._fail(exc)

    def _cancel_jobs(self) -> None:
        for name in ("_frame_job", "_hide_job"):
            job = getattr(self, name)
            setattr(self, name, None)
            if job is not None:
                self._master.after_cancel(job)

    def _fail(self, exc: Exception) -> None:
        if self._failed:
            return
        self._failed = True
        # Exception text could echo UI internals; the type is enough to diagnose.
        diagnostics.warning(
            "Recording overlay disabled after a UI error.", exception=exc
        )
        self.close()


class OverlayWindow:
    """Borderless, topmost, non-activating pill above the primary work area."""

    def __init__(self, master: tk.Misc) -> None:
        self._window = window = tk.Toplevel(master)
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        self._scale = window.winfo_fpixels("1i") / 96
        self._font = _load_font(self._scale)
        window.update_idletasks()
        self._hwnd = _make_passive(window)
        if sys.platform == "win32" and self._hwnd is None:
            window.destroy()
            raise RuntimeError("Could not make recording overlay passive")
        self._geometry: tuple[int, int, int, int] | None = None
        self._visible = False
        self._state = HIDDEN
        self._cancel_callback: Callable[[], None] | None = None
        self._recovery_callback: Callable[[bool], None] | None = None
        self._hover: _Action | None = None
        self._tooltip_job: str | None = None
        self._tooltip: tk.Toplevel | None = None
        # Only platforms without per-pixel transparency show the pill in a widget.
        self._label: tk.Label | None = None
        self._photo: ImageTk.PhotoImage | None = None
        if self._hwnd is None:
            self._label = tk.Label(window, borderwidth=0)
            self._label.pack(fill="both", expand=True)
        window.bind("<Button-1>", self._on_click)
        window.bind("<Motion>", self._on_motion)
        window.bind("<Leave>", self._on_leave)

    def set_cancel_callback(self, callback: Callable[[], None]) -> None:
        self._cancel_callback = callback

    def set_recovery_callback(self, callback: Callable[[bool], None]) -> None:
        self._recovery_callback = callback

    def _action_at(self, event: tk.Event[tk.Misc]) -> _Action | None:
        if self._geometry is None:
            return None
        width, height = self._geometry[2:]
        right = (width - event.x) / self._scale
        if self._state == RECOVERY and 0 <= event.y < height:
            if 0 < right <= _ACTION_WIDTH:
                return "Discard transcription"
            if _ACTION_WIDTH < right <= 2 * _ACTION_WIDTH:
                return "Retry copy"
        if (
            self._state in _ANIMATED_STATES
            and 2 <= right <= 34
            and 2 * self._scale <= event.y <= height - 2 * self._scale
        ):
            return "Cancel dictation"
        return None

    def _on_click(self, event: tk.Event[tk.Misc]) -> Literal["break"]:
        action = self._action_at(event)
        if action == "Cancel dictation" and self._cancel_callback:
            self._cancel_callback()
        elif (
            action in {"Retry copy", "Discard transcription"}
            and self._recovery_callback
        ):
            self._recovery_callback(action == "Retry copy")
        return "break"

    def _on_motion(self, event: tk.Event[tk.Misc]) -> None:
        self._set_hover(self._action_at(event))

    def _set_hover(self, hover: _Action | None) -> None:
        if hover != self._hover:
            self._hover = hover
            self._clear_tooltip()
            # Recovery is static, so there is no animation frame to repaint it.
            if self._state == RECOVERY:
                self.show(RECOVERY, self._message, 0)
            if hover:
                self._tooltip_job = self._window.after(500, self._show_tooltip)

    def _on_leave(self, event: tk.Event[tk.Misc] | None = None) -> None:
        self._set_hover(None)

    def _clear_tooltip(self) -> None:
        if self._tooltip_job is not None:
            self._window.after_cancel(self._tooltip_job)
            self._tooltip_job = None
        if self._tooltip is not None:
            self._tooltip.destroy()
            self._tooltip = None

    def _show_tooltip(self) -> None:
        try:
            self._create_tooltip()
        except Exception as exc:
            with contextlib.suppress(Exception):
                self._clear_tooltip()
            diagnostics.warning("Overlay tooltip unavailable.", exception=exc)

    def _create_tooltip(self) -> None:
        self._tooltip_job = None
        if not self._hover:
            return
        tip = self._tooltip = tk.Toplevel(self._window)
        tip.withdraw()
        tip.overrideredirect(True)
        tip.attributes("-topmost", True)
        if sys.platform == "win32":
            # WS_EX_LAYERED needs layered attributes before Windows paints it.
            tip.attributes("-transparentcolor", _TRANSPARENT_KEY)
        tk.Label(
            tip, text=self._hover, bg=_PILL_COLOR, fg=_ICON_COLOR, padx=8, pady=4
        ).pack()
        assert self._geometry is not None
        x, y, width, _height = self._geometry
        tip.update_idletasks()
        offset = 1.5 if self._hover == "Retry copy" else 0.5
        center = x + width - round(offset * _ACTION_WIDTH * self._scale)
        tip.geometry(
            f"+{center - tip.winfo_reqwidth() // 2}+{y - tip.winfo_reqheight() - 6}"
        )
        tip.update_idletasks()
        hwnd = _make_passive(tip)
        if hwnd is not None:
            ctypes.windll.user32.SetWindowPos(
                hwnd,
                _HWND_TOPMOST,
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
            )
        elif sys.platform != "win32":
            tip.deiconify()
        else:
            # Never fall back to Tk deiconify on Windows, which may steal focus.
            self._clear_tooltip()

    def show(
        self, state: str, message: str, elapsed: float, levels: Sequence[float] = ()
    ) -> None:
        if state != self._state:
            self._hover = None
            self._clear_tooltip()
        self._state = state
        self._message = message
        # Size for every message the state can show, so buttons stay put as it changes.
        labels = {
            RECORDING: _TIMER_WIDTH_LABELS,
            RECOVERY: _RECOVERY_MESSAGES,
            PROCESSING: _PROCESSING_MESSAGES,
        }.get(state, (message,))
        text_width = math.ceil(max(self._font.getlength(label) for label in labels))
        size = overlay_size(state, text_width, self._scale)
        image = render_pill(
            state, message, elapsed, levels, size, self._scale, self._font, self._hover
        )

        if not self._visible or self._geometry is None or self._geometry[2:] != size:
            x, y = overlay_position(_primary_work_area(self._window), size, self._scale)
            self._geometry = (x, y, *size)
            self._window.geometry(f"{size[0]}x{size[1]}+{x}+{y}")
        self._present(image)

        if not self._visible:
            self._show_window()
            self._visible = True

    def hide(self) -> None:
        self._state = HIDDEN
        self._on_leave()
        if not self._visible:
            return
        self._visible = False
        if self._hwnd is not None:
            ctypes.windll.user32.ShowWindow(self._hwnd, _SW_HIDE)
        else:
            self._window.withdraw()

    def destroy(self) -> None:
        self._clear_tooltip()
        self._visible = False
        self._window.destroy()

    def _show_window(self) -> None:
        if self._hwnd is None:
            self._window.deiconify()
            return
        # Tk's deiconify may activate the window; show it natively without focus.
        self._window.update_idletasks()
        ctypes.windll.user32.SetWindowPos(
            self._hwnd,
            _HWND_TOPMOST,
            0,
            0,
            0,
            0,
            _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
        )

    def _present(self, image: Image.Image) -> None:
        assert self._geometry is not None
        if self._hwnd is not None:
            _update_layered_window(self._hwnd, image, self._geometry[:2])
        elif self._label is not None:
            self._photo = ImageTk.PhotoImage(image, master=self._window)
            self._label.configure(image=self._photo)


def overlay_size(state: str, text_width: int, scale: float) -> tuple[int, int]:
    """Return the pill's physical size for ``state``."""
    height = round(_PILL_HEIGHT * scale)
    if state == RECORDING:
        # The timer sits left of the waveform, one icon gap away.
        return round(
            (_RECORDING_PILL_WIDTH + _TEXT_ICON_GAP) * scale + text_width
        ), height
    right = {
        RECOVERY: _TEXT_ICON_GAP + 2 * _ACTION_WIDTH,
        PROCESSING: _TEXT_PADDING + _CANCEL_WIDTH,
    }.get(state, _TEXT_PADDING)
    chrome = (_TEXT_PADDING + _TEXT_ICON_SIZE + _TEXT_ICON_GAP + right) * scale
    return round(chrome + text_width), height


def overlay_position(
    work_area: tuple[int, int, int, int], size: tuple[int, int], scale: float
) -> tuple[int, int]:
    """Center the pill horizontally just above the work area's bottom edge."""
    left, _top, right, bottom = work_area
    width, height = size
    x = left + (right - left - width) // 2
    y = bottom - height - round(_BOTTOM_MARGIN * scale)
    return x, y


def _primary_work_area(window: tk.Toplevel) -> tuple[int, int, int, int]:
    """Return the primary display's taskbar-free area in physical pixels."""
    if sys.platform == "win32":
        with contextlib.suppress(AttributeError, OSError):
            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(
                _SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
            ):
                return rect.left, rect.top, rect.right, rect.bottom
    return 0, 0, window.winfo_screenwidth(), window.winfo_screenheight()


def _make_passive(window: tk.Toplevel) -> int | None:
    """Keep the window non-activating while accepting clicks on opaque pixels."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        user32.SetWindowLongPtrW.argtypes = [
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_ssize_t,
        ]
        user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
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
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL

        # The Tk wrapper frame is the real top-level window.
        hwnd = int(window.wm_frame(), 16)
        style = user32.GetWindowLongPtrW(hwnd, _GWL_EXSTYLE)
        user32.SetWindowLongPtrW(
            hwnd,
            _GWL_EXSTYLE,
            (style & ~_WS_EX_TRANSPARENT)
            | _WS_EX_LAYERED
            | _WS_EX_NOACTIVATE
            | _WS_EX_TOOLWINDOW,
        )
        return hwnd
    except (AttributeError, OSError, ValueError, tk.TclError):
        return None


def _update_layered_window(
    hwnd: int, image: Image.Image, position: tuple[int, int]
) -> None:
    """Show ``image`` as the window's pixels, position, and per-pixel transparency."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND,
        wintypes.HDC,
        ctypes.POINTER(wintypes.POINT),
        ctypes.POINTER(wintypes.SIZE),
        wintypes.HDC,
        ctypes.POINTER(wintypes.POINT),
        wintypes.COLORREF,
        ctypes.POINTER(_BlendFunction),
        wintypes.DWORD,
    ]
    user32.UpdateLayeredWindow.restype = wintypes.BOOL
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(_BitmapInfoHeader),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]

    width, height = image.size
    # Windows expects BGRA with color already multiplied by alpha.
    pixels = image.convert("RGBa").tobytes("raw", "BGRa")
    header = _BitmapInfoHeader(
        biSize=ctypes.sizeof(_BitmapInfoHeader),
        biWidth=width,
        biHeight=-height,  # Negative means the first row is the top.
        biPlanes=1,
        biBitCount=32,
    )
    bits = ctypes.c_void_p()
    memory_dc = gdi32.CreateCompatibleDC(None)
    bitmap = None
    previous = None
    try:
        bitmap = gdi32.CreateDIBSection(
            memory_dc, ctypes.byref(header), 0, ctypes.byref(bits), None, 0
        )
        if not bitmap or not bits:
            raise ctypes.WinError(ctypes.get_last_error())
        ctypes.memmove(bits, pixels, len(pixels))
        previous = gdi32.SelectObject(memory_dc, bitmap)
        if not user32.UpdateLayeredWindow(
            hwnd,
            None,
            ctypes.byref(wintypes.POINT(*position)),
            ctypes.byref(wintypes.SIZE(width, height)),
            memory_dc,
            ctypes.byref(wintypes.POINT(0, 0)),
            0,
            ctypes.byref(_BlendFunction(0, 0, 255, _AC_SRC_ALPHA)),
            _ULW_ALPHA,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        if previous:
            gdi32.SelectObject(memory_dc, previous)
        if bitmap:
            gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memory_dc)


def _load_font(scale: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = _FONT_PIXELS * scale
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def render_pill(
    state: str,
    message: str,
    elapsed: float,
    levels: Sequence[float],
    size: tuple[int, int],
    scale: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    hover: _Action | None,
) -> Image.Image:
    """Draw the pill with smooth edges on a transparent background."""
    width, height = (side * _SUPERSAMPLE for side in size)
    unit = scale * _SUPERSAMPLE
    center_y = height / 2
    # Transparent pixels keep the pill color so reduced edges gain no dark fringe.
    image = Image.new("RGBA", (width, height), (*ImageColor.getrgb(_PILL_COLOR), 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (0, 0, width - 1, height - 1), radius=height / 2, fill=_PILL_COLOR
    )

    icon_left = _TEXT_PADDING * unit
    if state == RECORDING:
        # The waveform keeps its place relative to the X as the timer adds width.
        waveform_x = width - (_RECORDING_PILL_WIDTH - _WAVEFORM_CENTER) * unit
        _draw_history(draw, waveform_x, center_y, levels, unit)
    elif state == PROCESSING:
        _draw_spinner(draw, icon_left + 8 * unit, center_y, elapsed, unit)
    elif state == SUCCESS:
        _draw_checkmark(draw, icon_left, center_y, unit)
    elif state in {ERROR, NOTICE, RECOVERY}:
        _draw_warning(draw, icon_left, center_y, unit)
    else:
        _draw_x(draw, icon_left + 8 * unit, center_y, unit)

    if state in _ANIMATED_STATES or state == RECOVERY:
        dividers = (
            (_ACTION_WIDTH, 2 * _ACTION_WIDTH)
            if state == RECOVERY
            else (_CANCEL_WIDTH,)
        )
        for offset in dividers:
            x = width - offset * unit
            draw.rectangle(
                (x - unit / 2, 8 * unit, x + unit / 2, height - 8 * unit),
                fill=_TRACK_COLOR,
            )
        close_x = width - _ACTION_WIDTH * unit / 2
        retry_x = close_x - _ACTION_WIDTH * unit
        if hover:
            hover_x = retry_x if hover == "Retry copy" else close_x
            _draw_dot(draw, hover_x, center_y, 16 * unit, _TRACK_COLOR)
        if state == RECOVERY:
            _draw_retry(draw, retry_x, center_y, unit)
        _draw_x(draw, close_x, center_y, unit)

    image = image.reduce(_SUPERSAMPLE)
    if message:
        if state == RECORDING:
            # The timer has no icon; the countdown ("15s") is amber, "0:42" is not.
            text_left = _TEXT_PADDING
            color = _ERROR_COLOR if message.endswith("s") else _ICON_COLOR
        else:
            text_left = _TEXT_PADDING + _TEXT_ICON_SIZE + _TEXT_ICON_GAP
            color = _ICON_COLOR
        # The font smooths itself, so text is drawn at final size to stay crisp.
        ImageDraw.Draw(image).text(
            (text_left * scale, size[1] / 2),
            message,
            anchor="lm",
            fill=color,
            font=font,
        )
    return image


def _draw_dot(
    draw: ImageDraw.ImageDraw, x: float, y: float, radius: float, color: str
) -> None:
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def _draw_stroke(
    draw: ImageDraw.ImageDraw,
    points: Sequence[tuple[float, float]],
    width: float,
    color: str,
) -> None:
    """Draw connected lines with round ends and corners."""
    draw.line(points, fill=color, width=round(width))
    for x, y in points:
        _draw_dot(draw, x, y, width / 2, color)


def _draw_retry(draw: ImageDraw.ImageDraw, x: float, y: float, unit: float) -> None:
    radius = 6 * unit
    draw.arc(
        (x - radius, y - radius, x + radius, y + radius),
        10,
        330,
        fill=_ERROR_COLOR,
        width=round(1.8 * unit),
    )
    _draw_stroke(
        draw,
        [
            (x + unit, y - 2 * unit),
            (x + 5 * unit, y - 2 * unit),
            (x + 5 * unit, y - 6 * unit),
        ],
        1.8 * unit,
        _ERROR_COLOR,
    )


def _draw_x(
    draw: ImageDraw.ImageDraw, center_x: float, center_y: float, scale: float
) -> None:
    arm = 4 * scale
    for direction in (-1, 1):
        _draw_stroke(
            draw,
            [
                (center_x - arm, center_y - direction * arm),
                (center_x + arm, center_y + direction * arm),
            ],
            2 * scale,
            _ICON_COLOR,
        )


def recording_timer_text(elapsed: float, limit: float | None) -> str:
    """Return ``m:ss`` elapsed, or whole seconds left (``15s``) near the limit."""
    if limit is not None and limit - elapsed <= COUNTDOWN_SECONDS:
        return f"{max(1, math.ceil(limit - elapsed))}s"
    minutes, seconds = divmod(int(elapsed), 60)
    return f"{minutes}:{seconds:02d}"


def audio_level(block: np.ndarray) -> float:
    """Map a block's loudness to 0 (dot) through 1 (full height)."""
    rms = float(np.sqrt(np.mean(np.square(block))))
    decibels = 20 * math.log10(max(rms, 1e-7))
    return min(1.0, max(0.0, (decibels - _LEVEL_FLOOR_DB) / _LEVEL_RANGE_DB))


def _draw_history(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    center_y: float,
    levels: Sequence[float],
    scale: float,
) -> None:
    """Draw one bar per audio block, newest on the right; silence is a dot."""
    radius = 1.5 * scale
    spacing = 5.5 * scale
    padded = [0.0] * (HISTORY_BARS - len(levels)) + list(levels)
    for index, level in enumerate(padded):
        half = 10.5 * level * scale + radius
        x = center_x + (index - (HISTORY_BARS - 1) / 2) * spacing
        draw.rounded_rectangle(
            (x - radius, center_y - half, x + radius, center_y + half),
            radius=radius,
            fill=_ICON_COLOR,
        )


def _draw_spinner(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    center_y: float,
    elapsed: float,
    scale: float,
) -> None:
    line_width = 2.5 * scale
    radius = 8 * scale
    outer = radius + line_width / 2
    box = (center_x - outer, center_y - outer, center_x + outer, center_y + outer)
    draw.ellipse(box, outline=_TRACK_COLOR, width=round(line_width))
    start = (elapsed * 400) % 360
    draw.arc(box, start, start + 100, fill=_ICON_COLOR, width=round(line_width))
    for angle in (math.radians(start), math.radians(start + 100)):
        _draw_dot(
            draw,
            center_x + radius * math.cos(angle),
            center_y + radius * math.sin(angle),
            line_width / 2,
            _ICON_COLOR,
        )


def _draw_checkmark(
    draw: ImageDraw.ImageDraw, left: float, center_y: float, scale: float
) -> None:
    _draw_stroke(
        draw,
        [
            (left + 1 * scale, center_y),
            (left + 6 * scale, center_y + 5 * scale),
            (left + 15 * scale, center_y - 5 * scale),
        ],
        2.5 * scale,
        _SUCCESS_COLOR,
    )


def _draw_warning(
    draw: ImageDraw.ImageDraw, left: float, center_y: float, scale: float
) -> None:
    corners = [
        (left + 8 * scale, center_y - 7 * scale),
        (left + 16 * scale, center_y + 7 * scale),
        (left, center_y + 7 * scale),
    ]
    draw.polygon(corners, fill=_ERROR_COLOR)
    _draw_stroke(draw, [*corners, corners[0]], 1.5 * scale, _ERROR_COLOR)
    mark_x = left + 8 * scale
    _draw_stroke(
        draw,
        [(mark_x, center_y - 2.5 * scale), (mark_x, center_y + 2 * scale)],
        2 * scale,
        _PILL_COLOR,
    )
    _draw_dot(draw, mark_x, center_y + 4.5 * scale, 1.1 * scale, _PILL_COLOR)
