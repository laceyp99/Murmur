import ctypes
import math
import sys

import numpy as np
import pytest

from src import recording_overlay as overlay_module
from src.recording_overlay import (
    ERROR,
    HIDDEN,
    HISTORY_BARS,
    NOTICE,
    NOTICE_HIDE_MS,
    PROCESSING,
    RECORDING,
    RECOVERY,
    SUCCESS,
    SUCCESS_HIDE_MS,
    SUCCESS_MESSAGE,
    RecordingOverlay,
    audio_level,
)


class FakeMaster:
    """Record Tk ``after`` jobs so tests can fire or inspect them."""

    def __init__(self):
        self.jobs = {}
        self.cancelled = []
        self._next_id = 0

    def after(self, delay_ms, callback):
        self._next_id += 1
        job_id = f"after#{self._next_id}"
        self.jobs[job_id] = (delay_ms, callback)
        return job_id

    def after_cancel(self, job_id):
        self.cancelled.append(job_id)
        self.jobs.pop(job_id, None)

    def delays(self):
        return sorted(delay for delay, _callback in self.jobs.values())

    def fire(self, delay_ms):
        [job_id] = [
            job_id for job_id, (delay, _cb) in self.jobs.items() if delay == delay_ms
        ]
        _delay, callback = self.jobs.pop(job_id)
        callback()


class FakeView:
    def __init__(self, master, fail_on_show=False):
        self.master = master
        self.fail_on_show = fail_on_show
        self.shown = []
        self.levels = []
        self.hide_calls = 0
        self.destroyed = False

    def set_recovery_callback(self, callback):
        self.recover = callback

    def show(self, state, message, elapsed, levels=()):
        if self.fail_on_show:
            raise RuntimeError("canvas broke")
        self.shown.append((state, message, elapsed))
        self.levels.append(list(levels))

    def hide(self):
        self.hide_calls += 1

    def destroy(self):
        self.destroyed = True


def make_overlay(audio_source=None, **view_options):
    master = FakeMaster()
    views = []

    def factory(parent):
        view = FakeView(parent, **view_options)
        views.append(view)
        return view

    clock_values = iter(float(tick) for tick in range(1000))
    overlay = RecordingOverlay(
        master,
        view_factory=factory,
        clock=lambda: next(clock_values),
        audio_source=audio_source,
    )
    return overlay, master, views


def test_recording_shows_bars_and_keeps_animating():
    overlay, master, views = make_overlay()

    assert overlay.request(RECORDING, session=1) is True
    [view] = views
    assert view.shown[0][0] == RECORDING
    assert master.delays() == [overlay_module.ANIMATION_FRAME_MS]

    master.fire(overlay_module.ANIMATION_FRAME_MS)

    assert len(view.shown) == 2
    assert view.shown[1][0] == RECORDING
    assert view.shown[1][2] > view.shown[0][2]
    assert master.delays() == [overlay_module.ANIMATION_FRAME_MS]


@pytest.mark.parametrize(
    ("elapsed", "limit", "text"),
    [
        (0.0, 300.0, "0:00"),
        (42.9, 300.0, "0:42"),
        (125.0, None, "2:05"),
        (284.9, 300.0, "4:44"),
        (285.0, 300.0, "15s"),
        (285.5, 300.0, "15s"),
        (299.9, 300.0, "1s"),
        (300.4, 300.0, "1s"),
    ],
)
def test_recording_timer_counts_up_then_down_before_the_limit(elapsed, limit, text):
    assert overlay_module.recording_timer_text(elapsed, limit) == text


def test_recording_pill_counts_down_to_the_limit_and_resets_each_session():
    master = FakeMaster()
    now = [0.0]
    overlay = RecordingOverlay(
        master,
        view_factory=FakeView,
        clock=lambda: now[0],
        recording_limit=lambda: 30.0,
    )

    overlay.request(RECORDING, 1)
    for now[0] in (14.0, 16.0):
        master.fire(overlay_module.ANIMATION_FRAME_MS)
    overlay.request(RECORDING, 2)

    assert [message for _state, message, _elapsed in overlay._view.shown] == [
        "0:00",
        "0:14",
        "14s",
        "0:00",
    ]


def test_stage_label_change_keeps_the_spinner_running():
    now = [1.0]
    overlay = RecordingOverlay(
        FakeMaster(), view_factory=FakeView, clock=lambda: now[0]
    )

    overlay.request(PROCESSING, 1, overlay_module.PROCESSING_TRANSCRIBING)
    now[0] = 3.0
    overlay.request(PROCESSING, 1, overlay_module.PROCESSING_CLEANING_UP)
    now[0] = 4.0
    overlay.request(PROCESSING, 2, overlay_module.PROCESSING_TRANSCRIBING)

    # Elapsed drives the spinner angle; only a new session restarts it.
    assert [elapsed for _state, _message, elapsed in overlay._view.shown] == [
        0.0,
        2.0,
        0.0,
    ]


def test_recording_timer_survives_an_unreadable_limit():
    def broken_limit():
        raise RuntimeError("config broke")

    overlay = RecordingOverlay(
        FakeMaster(),
        view_factory=FakeView,
        clock=lambda: 290.0,
        recording_limit=broken_limit,
    )

    assert overlay.request(RECORDING, 1) is True
    assert overlay._view.shown[-1][1] == "0:00"


@pytest.mark.parametrize(("timer", "amber"), [("0:42", False), ("15s", True)])
def test_only_the_countdown_is_drawn_in_amber(timer, amber):
    font = overlay_module._load_font(1)
    size = overlay_module.overlay_size(RECORDING, 40, 1)
    image = overlay_module.render_pill(
        RECORDING, timer, 0.0, [], size, 1, font, hover=None
    )
    pixels = np.asarray(image)[..., :3].astype(int)
    amber_rgb = np.array([0xFB, 0xBF, 0x24])

    assert bool((np.abs(pixels - amber_rgb).sum(axis=-1) < 40).any()) is amber


def test_audio_level_maps_silence_to_zero_and_rises_with_loudness():
    def tone(amplitude):
        return np.full((1600, 1), amplitude, dtype=np.float32)

    quiet, normal = audio_level(tone(0.005)), audio_level(tone(0.03))

    assert audio_level(tone(0.0)) == 0.0
    assert 0.0 < quiet < normal < 1.0
    assert audio_level(tone(1.0)) == 1.0


def test_recording_refreshes_levels_and_processing_stops_reading_audio():
    blocks = []
    requested = []

    def source(count):
        requested.append(count)
        return blocks[-count:]

    overlay, master, views = make_overlay(audio_source=source)
    overlay.request(RECORDING, 1)
    blocks.append(np.full((1600, 1), 1.0, dtype=np.float32))
    master.fire(overlay_module.ANIMATION_FRAME_MS)
    overlay.request(PROCESSING, 1)

    assert views[0].levels == [[], [1.0], []]
    assert requested == [HISTORY_BARS, HISTORY_BARS]


def test_level_failure_warns_once_and_keeps_recording_pill(capsys):
    def source(_count):
        raise ValueError("private audio detail")

    overlay, master, views = make_overlay(audio_source=source)
    assert overlay.request(RECORDING, 1)
    master.fire(overlay_module.ANIMATION_FRAME_MS)

    output = capsys.readouterr().out
    assert views[0].levels == [[], []]
    assert overlay.state == RECORDING
    assert output.count("Overlay audio levels unavailable.") == 1
    assert "private audio detail" not in output


def test_processing_replaces_recording_animation():
    overlay, master, views = make_overlay()
    overlay.request(RECORDING, session=1)
    [recording_job] = master.jobs

    overlay.request(PROCESSING, session=1)

    assert recording_job in master.cancelled
    assert views[0].shown[-1][:2] == (PROCESSING, "")
    assert master.delays() == [overlay_module.ANIMATION_FRAME_MS]


@pytest.mark.parametrize(
    ("state", "message", "shown_message", "hide_delay"),
    [
        (SUCCESS, "", SUCCESS_MESSAGE, SUCCESS_HIDE_MS),
        (
            SUCCESS,
            "Copied; cleanup skipped",
            "Copied; cleanup skipped",
            SUCCESS_HIDE_MS,
        ),
        (ERROR, "Transcription failed", "Transcription failed", 3000),
        (
            ERROR,
            "Copied; some audio lost",
            "Copied; some audio lost",
            3000,
        ),
    ],
)
def test_result_states_stop_animation_and_auto_hide(
    state, message, shown_message, hide_delay
):
    overlay, master, views = make_overlay()
    overlay.request(PROCESSING, session=1)

    overlay.request(state, session=1, message=message)

    assert views[0].shown[-1][:2] == (state, shown_message)
    assert master.delays() == [hide_delay]

    master.fire(hide_delay)

    assert overlay.state == HIDDEN
    assert views[0].hide_calls == 1
    assert master.jobs == {}


def test_startup_notice_shows_message_then_auto_hides():
    overlay, master, views = make_overlay()

    assert overlay.request(NOTICE, session=0, message="Settings repaired") is True

    assert views[0].shown[-1][:2] == (NOTICE, "Settings repaired")
    assert master.delays() == [NOTICE_HIDE_MS]

    master.fire(NOTICE_HIDE_MS)

    assert overlay.state == HIDDEN
    assert views[0].hide_calls == 1


def test_late_events_cannot_hide_or_replace_newer_session():
    overlay, master, views = make_overlay()
    overlay.request(RECORDING, session=1)
    overlay.request(RECORDING, session=2)

    assert overlay.request(PROCESSING, session=1) is False
    assert overlay.request(ERROR, session=1, message="old") is False
    assert overlay.request(HIDDEN, session=1) is False

    assert overlay.state == RECORDING
    assert views[0].shown[-1][0] == RECORDING
    assert master.delays() == [overlay_module.ANIMATION_FRAME_MS]


def test_session_stages_cannot_move_backwards():
    overlay, _master, views = make_overlay()
    overlay.request(SUCCESS, session=3)

    assert overlay.request(PROCESSING, session=3) is False
    assert overlay.request(RECORDING, session=3) is False
    assert views[0].shown[-1][0] == SUCCESS


def test_new_recording_cancels_pending_result_hide():
    overlay, master, _views = make_overlay()
    overlay.request(ERROR, session=1, message="No speech detected")
    [hide_job] = master.jobs

    overlay.request(RECORDING, session=2)

    assert hide_job in master.cancelled
    assert overlay.state == RECORDING
    assert master.delays() == [overlay_module.ANIMATION_FRAME_MS]


def test_hidden_request_hides_without_creating_window_first():
    overlay, master, views = make_overlay()

    assert overlay.request(HIDDEN) is True
    assert views == []

    overlay.request(RECORDING, session=1)
    overlay.request(HIDDEN)

    assert views[0].hide_calls == 1
    assert master.jobs == {}


def test_recovery_persists_until_retry_succeeds_or_app_hides_it():
    calls = []
    master = FakeMaster()
    view = FakeView(master)
    overlay = RecordingOverlay(
        master,
        view_factory=lambda _: view,
        on_recovery=lambda session, retry: calls.append((session, retry)),
    )
    overlay.request(PROCESSING, 4)
    assert overlay.request(RECOVERY, 4, "Couldn't copy")
    view.recover(True)
    assert overlay.request(RECOVERY, 4, "Expires soon")
    assert view.shown[-1][:2] == (RECOVERY, "Expires soon")
    assert not master.jobs
    assert overlay.request(SUCCESS, 4)
    assert master.delays() == [SUCCESS_HIDE_MS]
    assert not overlay.request(RECOVERY, 4, "Expires soon")
    view.recover(False)

    assert overlay.request(RECOVERY, 5, "Couldn't copy")
    view.recover(False)
    assert overlay.request(HIDDEN, 5)
    view.recover(True)
    assert not master.jobs
    assert view.hide_calls == 1
    assert calls == [(4, True), (5, False)]


def test_unknown_state_is_ignored_without_disabling_overlay():
    overlay, _master, views = make_overlay()

    assert overlay.request("listening", session=1) is False
    assert overlay.request(RECORDING, session=1) is True
    assert len(views) == 1


def test_window_creation_failure_logs_once_and_disables_overlay(capsys):
    master = FakeMaster()
    attempts = []

    def failing_factory(parent):
        attempts.append(parent)
        raise RuntimeError("secret text")

    overlay = RecordingOverlay(master, view_factory=failing_factory)

    assert overlay.request(RECORDING, session=1) is False
    assert overlay.request(PROCESSING, session=1) is False

    assert len(attempts) == 1
    output = capsys.readouterr().out
    assert output.count("Recording overlay disabled after a UI error") == 1
    assert "RuntimeError" in output
    assert "secret text" not in output


def test_failed_passive_style_destroys_window_instead_of_showing_it(monkeypatch):
    class FakeWindow:
        destroyed = False

        def withdraw(self):
            pass

        def overrideredirect(self, _value):
            pass

        def attributes(self, *_args):
            pass

        def configure(self, **_kwargs):
            pass

        def winfo_fpixels(self, _value):
            return 96

        def update_idletasks(self):
            pass

        def destroy(self):
            self.destroyed = True

    window = FakeWindow()

    monkeypatch.setattr(overlay_module.sys, "platform", "win32")
    monkeypatch.setattr(overlay_module.tk, "Toplevel", lambda _master: window)
    monkeypatch.setattr(overlay_module, "_make_passive", lambda _window: None)

    with pytest.raises(RuntimeError, match="passive"):
        overlay_module.OverlayWindow(object())

    assert window.destroyed is True


def test_animation_failure_disables_and_destroys_window(capsys):
    overlay, master, views = make_overlay()
    overlay.request(RECORDING, session=1)
    views[0].fail_on_show = True

    master.fire(overlay_module.ANIMATION_FRAME_MS)

    assert views[0].destroyed is True
    assert master.jobs == {}
    assert overlay.request(PROCESSING, session=1) is False
    assert capsys.readouterr().out.count("Recording overlay disabled") == 1


def test_close_cancels_timers_and_destroys_window():
    overlay, master, views = make_overlay()
    overlay.request(RECORDING, session=1)

    overlay.close()

    assert views[0].destroyed is True
    assert master.jobs == {}
    assert overlay.state == HIDDEN

    overlay.request(RECORDING, session=2)
    assert len(views) == 2


def test_overlay_size_fits_each_state_and_scale():
    recording = overlay_module.overlay_size(RECORDING, 32, 1.0)
    processing = overlay_module.overlay_size(PROCESSING, 80, 1.0)
    success = overlay_module.overlay_size(SUCCESS, 120, 1.0)

    # The timer adds its text and one gap to the left of the waveform.
    assert recording == (170 + 8 + 32, 36)
    # Spinner and label on the left, then the cancel button.
    assert processing == (2 * 14 + 16 + 8 + 38 + 80, 36)
    assert success == (2 * 14 + 16 + 8 + 120, 36)
    assert overlay_module.overlay_size(RECORDING, 48, 1.5) == (315, 54)


def test_cancelled_waits_for_workers_and_preserves_minimum_display_time():
    master = FakeMaster()
    now = [10.0]
    overlay = RecordingOverlay(master, view_factory=FakeView, clock=lambda: now[0])
    overlay.request(RECORDING, 1)
    overlay.request(overlay_module.CANCELLED, 1)
    assert master.jobs == {}
    assert overlay._view.shown[-1][1] == "Cancelled"
    now[0] = 10.25
    overlay.request(overlay_module.CANCELLED_DONE, 1)
    assert master.delays() == [750]
    for state in (RECORDING, PROCESSING, SUCCESS, ERROR, overlay_module.CANCELLED):
        assert overlay.request(state, 1) is False
    overlay.request(RECORDING, 2)
    assert master.delays() == [overlay_module.ANIMATION_FRAME_MS]


def test_cancelled_done_after_minimum_time_hides_without_extra_delay():
    master = FakeMaster()
    now = [10.0]
    overlay = RecordingOverlay(master, view_factory=FakeView, clock=lambda: now[0])
    overlay.request(overlay_module.CANCELLED, 1)
    now[0] = 12.0
    overlay.request(overlay_module.CANCELLED_DONE, 1)
    assert master.delays() == [0]
    master.fire(0)
    assert overlay.state == HIDDEN


def test_cancel_dispatches_displayed_session_only_while_active():
    calls = []
    overlay = RecordingOverlay(
        FakeMaster(), view_factory=FakeView, on_cancel=calls.append
    )
    overlay.request(RECORDING, 4)
    overlay.cancel()
    overlay.request(PROCESSING, 5)
    overlay.cancel()
    overlay.request(overlay_module.CANCELLED, 5)
    overlay.cancel()
    assert calls == [4, 5]


@pytest.mark.parametrize(
    "state", [RECORDING, PROCESSING, SUCCESS, NOTICE, ERROR, RECOVERY]
)
def test_rendered_pill_has_smooth_transparent_corners_and_solid_center(state):
    size = overlay_module.overlay_size(state, 0, 1.25)
    image = overlay_module.render_pill(
        state, "", 0.0, [], size, 1.25, overlay_module._load_font(1.25), hover=None
    )
    alpha = np.asarray(image)[..., 3]

    assert image.size == size
    assert alpha[0, 0] == alpha[-1, -1] == 0
    assert alpha[size[1] // 2, size[0] // 2] == 255
    assert ((alpha > 0) & (alpha < 255)).any()


def test_cancel_hit_target_is_scaled_and_ignores_other_pill_clicks():
    from types import SimpleNamespace

    view = overlay_module.OverlayWindow.__new__(overlay_module.OverlayWindow)
    view._state = RECORDING
    view._scale = 1.5
    view._geometry = (0, 0, 150, 54)
    calls = []
    view._cancel_callback = lambda: calls.append(True)
    view._on_click(SimpleNamespace(x=120, y=27))
    view._on_click(SimpleNamespace(x=40, y=27))
    view._state = SUCCESS
    view._on_click(SimpleNamespace(x=120, y=27))
    assert calls == [True]


def test_recovery_targets_repaint_on_hover_and_dispatch_separate_actions():
    from types import SimpleNamespace

    view = overlay_module.OverlayWindow.__new__(overlay_module.OverlayWindow)
    view._state = RECOVERY
    view._scale = 1.5
    view._geometry = (0, 0, 300, 54)
    view._window = FakeMaster()
    view._hover = view._tooltip_job = view._tooltip = None
    view._message = "Couldn't copy"
    paints = []
    view.show = lambda *_args: paints.append(view._hover)
    actions = []
    view.set_recovery_callback(actions.append)
    for x in (191, 192, 245, 246, 299):
        event = SimpleNamespace(x=x, y=27)
        view._on_motion(event)
        view._on_click(event)
    assert actions == [True, True, False, False]
    assert view._window.delays() == [500]
    view._on_leave()
    assert paints == ["Retry copy", "Discard transcription", None]
    assert not view._window.jobs


def test_cancel_callback_failure_does_not_disable_ui_or_print_private_text(capsys):
    def fail(_session):
        raise ValueError("private transcript")

    overlay = RecordingOverlay(FakeMaster(), view_factory=FakeView, on_cancel=fail)
    overlay.request(RECORDING, 1)
    overlay.cancel()
    assert overlay.request(PROCESSING, 1)
    error = capsys.readouterr().out
    assert "ValueError" in error
    assert "private transcript" not in error


@pytest.mark.parametrize("scale", [1, 1.25, 1.5])
def test_recovery_buttons_stay_in_place_when_warning_appears(monkeypatch, scale):
    from types import SimpleNamespace

    view = overlay_module.OverlayWindow.__new__(overlay_module.OverlayWindow)
    view._state = RECOVERY
    view._scale = scale
    view._hover = "Retry copy"
    view._visible = True
    view._geometry = None
    view._font = overlay_module._load_font(scale)
    view._window = SimpleNamespace(geometry=lambda _value: None)
    monkeypatch.setattr(view, "_present", lambda _image: None)
    monkeypatch.setattr(
        overlay_module, "_primary_work_area", lambda _window: (0, 0, 1920, 1040)
    )
    view.show(RECOVERY, "Couldn't copy", 0)
    original = view._geometry
    for message in ("Retry failed", "Expires soon"):
        view.show(RECOVERY, message, 0)
        assert view._geometry == original
        assert view._hover == "Retry copy"


def test_state_change_clears_hover_but_redraw_keeps_it(monkeypatch):
    from types import SimpleNamespace

    view = overlay_module.OverlayWindow.__new__(overlay_module.OverlayWindow)
    view._state = RECORDING
    view._scale = 1
    view._hover = "Cancel dictation"
    view._visible = True
    view._tooltip_job = None
    view._tooltip = None
    view._geometry = (0, 0, 170, 36)
    view._font = overlay_module._load_font(1)
    view._window = SimpleNamespace(geometry=lambda _value: None)
    monkeypatch.setattr(view, "_present", lambda _image: None)
    monkeypatch.setattr(
        overlay_module, "_primary_work_area", lambda _window: (0, 0, 1920, 1040)
    )

    view.show(RECORDING, "", 0.1)
    assert view._hover
    view.show(PROCESSING, overlay_module.PROCESSING_TRANSCRIBING, 0.0)
    assert not view._hover
    sized_for_both_stages = view._geometry[2:]
    view.show(PROCESSING, overlay_module.PROCESSING_CLEANING_UP, 0.0)
    assert view._geometry[2:] == sized_for_both_stages
    label_width = max(
        view._font.getlength(label)
        for label in (
            overlay_module.PROCESSING_TRANSCRIBING,
            overlay_module.PROCESSING_CLEANING_UP,
        )
    )
    assert sized_for_both_stages == overlay_module.overlay_size(
        PROCESSING, math.ceil(label_width), 1
    )


@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows drawing call")
def test_pill_draws_and_resizes_a_real_windows_window(monkeypatch):
    from ctypes import wintypes
    from types import SimpleNamespace

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    # A plain hidden window. A second Tk interpreter in one process can fail to load.
    hwnd = user32.CreateWindowExW(
        overlay_module._WS_EX_LAYERED, "Static", None, 0, 0, 0, 1, 1, *[None] * 4
    )
    assert hwnd, ctypes.WinError(ctypes.get_last_error())

    view = overlay_module.OverlayWindow.__new__(overlay_module.OverlayWindow)
    view._hwnd = hwnd
    view._state = HIDDEN
    view._scale = 1
    view._hover = None
    view._visible = True
    view._tooltip_job = None
    view._tooltip = None
    view._geometry = None
    view._font = overlay_module._load_font(1)
    view._window = SimpleNamespace(geometry=lambda _value: None)
    monkeypatch.setattr(
        overlay_module, "_primary_work_area", lambda _window: (0, 0, 1920, 1040)
    )
    try:
        for state, expected in (
            (RECORDING, (853, 988, 1066, 1024)),
            (PROCESSING, (878, 988, 1042, 1024)),
        ):
            view.show(state, "", 0.0, [0.5] * HISTORY_BARS)
            rect = wintypes.RECT()
            assert user32.GetWindowRect(hwnd, ctypes.byref(rect))
            assert (rect.left, rect.top, rect.right, rect.bottom) == expected
    finally:
        user32.DestroyWindow(hwnd)


def test_animation_redraw_preserves_hover_and_single_tooltip_timer():
    from types import SimpleNamespace

    view = overlay_module.OverlayWindow.__new__(overlay_module.OverlayWindow)
    view._state = RECORDING
    view._scale = 1
    view._geometry = (0, 0, 100, 36)
    view._hover = None
    view._tooltip_job = None
    view._tooltip = None
    view._window = FakeMaster()
    event = SimpleNamespace(x=82, y=18)
    view._on_motion(event)
    view._on_motion(event)
    assert view._hover
    assert view._window.delays() == [500]
    view._on_leave()
    assert not view._hover
    assert view._window.jobs == {}


@pytest.mark.parametrize(
    ("work_area", "size", "scale", "position"),
    [
        ((0, 0, 1920, 1040), (64, 36), 1.0, (928, 988)),
        ((0, 0, 2560, 1400), (96, 54), 1.5, (1232, 1322)),
        ((-1920, 0, 0, 1040), (64, 36), 1.0, (-992, 988)),
    ],
)
def test_overlay_position_centers_above_work_area_bottom(
    work_area, size, scale, position
):
    assert overlay_module.overlay_position(work_area, size, scale) == position
