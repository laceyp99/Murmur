"""
Passive on-screen recording status overlay for murmur.

Everything here runs on the shared CustomTkinter UI thread owned by
``settings_gui``. The overlay only reflects session state: it never reads audio
levels or transcript text and never takes focus. The pill accepts cancellation.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import sys
import time
import tkinter as tk
from ctypes import wintypes
from tkinter import font as tkfont
from typing import TYPE_CHECKING, Literal

from . import diagnostics

if TYPE_CHECKING:
    from collections.abc import Callable

HIDDEN = "hidden"
RECORDING = "recording"
PROCESSING = "processing"
SUCCESS = "success"
ERROR = "error"
# An amber message outside dictation, such as a startup warning.
NOTICE = "notice"
CANCELLED = "cancelled"
CANCELLED_DONE = "cancelled_done"
CANCELLED_HIDE_MS = 1000

SUCCESS_MESSAGE = "Copied to clipboard"
SUCCESS_HIDE_MS = 2000
ERROR_HIDE_MS = 3000
NOTICE_HIDE_MS = 5000
ANIMATION_FRAME_MS = 40

# A session's stages only move forward, so a late request cannot rewind it.
_SESSION_STAGES = {
    RECORDING: 0,
    PROCESSING: 1,
    SUCCESS: 2,
    ERROR: 2,
    NOTICE: 2,
    CANCELLED: 3,
    CANCELLED_DONE: 4,
}
_ANIMATED_STATES = frozenset({RECORDING, PROCESSING})

_TRANSPARENT_KEY = "#010203"
_PILL_COLOR = "#1c1c1e"
_ICON_COLOR = "#ffffff"
_TRACK_COLOR = "#4a4a4d"
_SUCCESS_COLOR = "#4ade80"
_ERROR_COLOR = "#fbbf24"

# Logical pixels at 96 DPI; scaled by the display DPI at draw time.
_PILL_HEIGHT = 36
_ICON_PILL_WIDTH = 100
_BOTTOM_MARGIN = 16
_TEXT_PADDING = 14
_TEXT_ICON_SIZE = 16
_TEXT_ICON_GAP = 8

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
        self._cancelled_at: float | None = None

    def cancel(self) -> None:
        """Dispatch cancellation for the displayed session only."""
        if self.state in _ANIMATED_STATES and self._on_cancel is not None:
            try:
                self._on_cancel(self._session)
            except Exception as exc:
                diagnostics.warning("Overlay cancellation failed.", exception=exc)

    def request(
        self, state: str, session: int | None = None, message: str = ""
    ) -> bool:
        """Show ``state`` for ``session`` unless a newer session or stage owns the overlay.

        ``HIDDEN`` always applies. Returns whether the request was applied.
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
        self._cancel_jobs()
        if self._view is None:
            self._view = self._view_factory(self._master)
            if hasattr(self._view, "set_cancel_callback"):
                self._view.set_cancel_callback(self.cancel)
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
        self._started_at = self._clock()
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
        elif state != CANCELLED:
            delay = {SUCCESS: SUCCESS_HIDE_MS, NOTICE: NOTICE_HIDE_MS}.get(
                state, ERROR_HIDE_MS
            )
            self._hide_job = self._master.after(delay, self._on_hide_timeout)
        return True

    def _render(self) -> None:
        assert self._view is not None
        self._view.show(self.state, self._message, self._clock() - self._started_at)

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
        window.configure(bg=_TRANSPARENT_KEY)
        if sys.platform == "win32":
            window.attributes("-transparentcolor", _TRANSPARENT_KEY)

        self._scale = window.winfo_fpixels("1i") / 96
        self._font = tkfont.Font(root=window, family="Segoe UI", size=10)
        self._canvas = tk.Canvas(
            window, bg=_TRANSPARENT_KEY, highlightthickness=0, borderwidth=0
        )
        self._canvas.pack(fill="both", expand=True)
        window.update_idletasks()
        self._hwnd = _make_passive(window)
        if sys.platform == "win32" and self._hwnd is None:
            window.destroy()
            raise RuntimeError("Could not make recording overlay passive")
        self._geometry: tuple[int, int, int, int] | None = None
        self._visible = False
        self._state = HIDDEN
        self._cancel_callback: Callable[[], None] | None = None
        self._hover = False
        self._tooltip_job: str | None = None
        self._tooltip: tk.Toplevel | None = None
        self._canvas.bind("<Button-1>", self._on_click)
        self._canvas.bind("<Motion>", self._on_motion)
        self._canvas.bind("<Leave>", self._on_leave)

    def set_cancel_callback(self, callback: Callable[[], None]) -> None:
        self._cancel_callback = callback

    def _in_cancel(self, event: tk.Event[tk.Canvas]) -> bool:
        if self._state not in _ANIMATED_STATES or self._geometry is None:
            return False
        width, height = self._geometry[2:]
        return width - 34 * self._scale <= event.x <= width - 2 * self._scale and (
            2 * self._scale <= event.y <= height - 2 * self._scale
        )

    def _on_click(self, event: tk.Event[tk.Canvas]) -> Literal["break"]:
        if self._in_cancel(event) and self._cancel_callback:
            self._cancel_callback()
        return "break"

    def _on_motion(self, event: tk.Event[tk.Canvas]) -> None:
        hover = self._in_cancel(event)
        if hover != self._hover:
            self._hover = hover
            self._canvas.itemconfigure(
                "cancel_hover", fill=_TRACK_COLOR if hover else _PILL_COLOR
            )
            self._clear_tooltip()
            if hover:
                self._tooltip_job = self._window.after(500, self._show_tooltip)

    def _on_leave(self, event: tk.Event[tk.Canvas] | None = None) -> None:
        self._hover = False
        self._canvas.itemconfigure("cancel_hover", fill=_PILL_COLOR)
        self._clear_tooltip()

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
        if not self._hover or self._state not in _ANIMATED_STATES:
            return
        tip = self._tooltip = tk.Toplevel(self._window)
        tip.withdraw()
        tip.overrideredirect(True)
        tip.attributes("-topmost", True)
        if sys.platform == "win32":
            # WS_EX_LAYERED needs layered attributes before Windows paints it.
            tip.attributes("-transparentcolor", _TRANSPARENT_KEY)
        tk.Label(
            tip, text="Cancel dictation", bg=_PILL_COLOR, fg=_ICON_COLOR, padx=8, pady=4
        ).pack()
        assert self._geometry is not None
        x, y, width, _height = self._geometry
        tip.geometry(
            f"+{x + width - round(100 * self._scale)}+{y - round(32 * self._scale)}"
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

    def show(self, state: str, message: str, elapsed: float) -> None:
        self._state = state
        if state not in _ANIMATED_STATES:
            self._on_leave()
        text_width = self._font.measure(message) if message else 0
        width, height = overlay_size(state, text_width, self._scale)
        self._draw(state, message, elapsed, width, height)

        if (
            not self._visible
            or self._geometry is None
            or self._geometry[2:] != (width, height)
        ):
            x, y = overlay_position(
                _primary_work_area(self._window), (width, height), self._scale
            )
            self._geometry = (x, y, width, height)
            self._canvas.configure(width=width, height=height)
            self._window.geometry(f"{width}x{height}+{x}+{y}")

        if not self._visible:
            self._show_window()
            self._visible = True

    def hide(self) -> None:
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

    def _draw(
        self, state: str, message: str, elapsed: float, width: int, height: int
    ) -> None:
        canvas, scale = self._canvas, self._scale
        canvas.delete("all")
        _draw_pill(canvas, width, height)
        center_y = height / 2

        if state == RECORDING:
            _draw_bars(canvas, 32 * scale, center_y, elapsed, scale)
        elif state == PROCESSING:
            _draw_spinner(canvas, 32 * scale, center_y, elapsed, scale)
        else:
            icon_left = _TEXT_PADDING * scale
            if state == SUCCESS:
                _draw_checkmark(canvas, icon_left, center_y, scale)
            elif state in {ERROR, NOTICE}:
                _draw_warning(canvas, icon_left, center_y, scale)
            else:
                _draw_x(canvas, icon_left + 8 * scale, center_y, scale)
            canvas.create_text(
                icon_left + (_TEXT_ICON_SIZE + _TEXT_ICON_GAP) * scale,
                center_y,
                text=message,
                anchor="w",
                fill=_ICON_COLOR,
                font=self._font,
            )
        if state in _ANIMATED_STATES:
            canvas.create_line(
                62 * scale, 8 * scale, 62 * scale, height - 8 * scale, fill=_TRACK_COLOR
            )
            canvas.create_oval(
                width - 34 * scale,
                2 * scale,
                width - 2 * scale,
                height - 2 * scale,
                outline="",
                fill=_TRACK_COLOR if self._hover else _PILL_COLOR,
                tags="cancel_hover",
            )
            _draw_x(canvas, width - 18 * scale, center_y, scale)


def overlay_size(state: str, text_width: int, scale: float) -> tuple[int, int]:
    """Return the pill's physical size; only text states widen it."""
    height = round(_PILL_HEIGHT * scale)
    if state in _ANIMATED_STATES:
        return round(_ICON_PILL_WIDTH * scale), height
    chrome = (2 * _TEXT_PADDING + _TEXT_ICON_SIZE + _TEXT_ICON_GAP) * scale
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


def _draw_pill(canvas: tk.Canvas, width: int, height: int) -> None:
    right = width - 1
    bottom = height - 1
    canvas.create_oval(0, 0, bottom, bottom, fill=_PILL_COLOR, outline="")
    canvas.create_oval(right - bottom, 0, right, bottom, fill=_PILL_COLOR, outline="")
    canvas.create_rectangle(
        height / 2, 0, width - height / 2, height, fill=_PILL_COLOR, outline=""
    )


def _draw_x(canvas: tk.Canvas, center_x: float, center_y: float, scale: float) -> None:
    for direction in (-1, 1):
        canvas.create_line(
            center_x - 4 * scale,
            center_y - direction * 4 * scale,
            center_x + 4 * scale,
            center_y + direction * 4 * scale,
            fill=_ICON_COLOR,
            width=2 * scale,
            capstyle=tk.ROUND,
        )


def _draw_bars(
    canvas: tk.Canvas, center_x: float, center_y: float, elapsed: float, scale: float
) -> None:
    """Three rounded bars with a fixed gentle pulse, not driven by audio."""
    bar_width = 4 * scale
    spacing = 9 * scale
    for index in range(3):
        phase = elapsed * 2 * math.pi / 1.2 - index * 0.8
        level = 0.5 + 0.5 * math.sin(phase)
        length = (6 + 12 * level) * scale
        # Round caps add half the bar width at each end.
        half = max(0.0, (length - bar_width) / 2)
        x = center_x + (index - 1) * spacing
        canvas.create_line(
            x,
            center_y - half,
            x,
            center_y + half,
            width=bar_width,
            capstyle=tk.ROUND,
            fill=_ICON_COLOR,
        )


def _draw_spinner(
    canvas: tk.Canvas, center_x: float, center_y: float, elapsed: float, scale: float
) -> None:
    radius = 8 * scale
    box = (
        center_x - radius,
        center_y - radius,
        center_x + radius,
        center_y + radius,
    )
    line_width = 2.5 * scale
    canvas.create_oval(*box, outline=_TRACK_COLOR, width=line_width)
    canvas.create_arc(
        *box,
        start=-(elapsed * 400) % 360,
        extent=100,
        style=tk.ARC,
        outline=_ICON_COLOR,
        width=line_width,
    )


def _draw_checkmark(
    canvas: tk.Canvas, left: float, center_y: float, scale: float
) -> None:
    canvas.create_line(
        [
            left + 1 * scale,
            center_y,
            left + 6 * scale,
            center_y + 5 * scale,
            left + 15 * scale,
            center_y - 5 * scale,
        ],
        width=2.5 * scale,
        capstyle=tk.ROUND,
        joinstyle=tk.ROUND,
        fill=_SUCCESS_COLOR,
    )


def _draw_warning(
    canvas: tk.Canvas, left: float, center_y: float, scale: float
) -> None:
    canvas.create_polygon(
        left + 8 * scale,
        center_y - 7 * scale,
        left + 16 * scale,
        center_y + 7 * scale,
        left,
        center_y + 7 * scale,
        fill=_ERROR_COLOR,
        outline=_ERROR_COLOR,
        joinstyle=tk.ROUND,
        width=1.5 * scale,
    )
    mark_x = left + 8 * scale
    canvas.create_line(
        mark_x,
        center_y - 2.5 * scale,
        mark_x,
        center_y + 2 * scale,
        width=2 * scale,
        capstyle=tk.ROUND,
        fill=_PILL_COLOR,
    )
    dot = 1.1 * scale
    canvas.create_oval(
        mark_x - dot,
        center_y + 4.5 * scale - dot,
        mark_x + dot,
        center_y + 4.5 * scale + dot,
        fill=_PILL_COLOR,
        outline="",
    )
