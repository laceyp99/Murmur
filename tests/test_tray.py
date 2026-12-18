import builtins
import importlib
import sys
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.tray import TrayManager


def test_src_main_imports_without_pystray_backend(monkeypatch):
    original_import = builtins.__import__

    def fake_import(name, global_vars=None, local_vars=None, fromlist=(), level=0):
        if name == "pystray" or name.startswith("pystray."):
            raise OSError('Bad display name ""')
        return original_import(name, global_vars, local_vars, fromlist, level)

    for module_name in list(sys.modules):
        if module_name.startswith(("src.main", "src.tray", "pystray", "Xlib")):
            sys.modules.pop(module_name, None)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    module = importlib.import_module("src.main")

    assert module.MurmurApp is not None


def test_tray_run_noops_when_pystray_import_fails(monkeypatch):
    original_import = builtins.__import__

    def fake_import(name, global_vars=None, local_vars=None, fromlist=(), level=0):
        if name == "pystray" or name.startswith("pystray."):
            raise OSError('Bad display name ""')
        return original_import(name, global_vars, local_vars, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    tray = TrayManager()
    tray.run()

    assert tray.icon is None


def test_tray_stop_before_run_prevents_icon_creation(monkeypatch):
    def unexpected_import(*args, **kwargs):
        raise AssertionError("Stopped tray must not load its backend")

    tray = TrayManager()
    tray.stop()
    monkeypatch.setattr(builtins, "__import__", unexpected_import)

    tray.run()

    assert tray.icon is None


def test_tray_stop_during_startup_is_honored_when_backend_ready(monkeypatch):
    tray = TrayManager()
    stops = []

    class Icon:
        visible = False
        running = False

        def __init__(self, *args):
            pass

        def run(self, setup):
            tray.stop()
            assert stops == [False]
            self.running = True
            setup(self)
            assert not self.running

        def stop(self):
            stops.append(self.running)
            self.running = False

    class Menu:
        SEPARATOR = object()

        def __init__(self, *args):
            pass

    monkeypatch.setitem(
        sys.modules,
        "pystray",
        SimpleNamespace(Icon=Icon, Menu=Menu, MenuItem=lambda *a, **kw: None),
    )
    monkeypatch.setattr(tray, "_create_image", lambda: None)

    tray.run()

    assert stops == [False, True]
    assert tray.icon is not None
    assert tray.icon.visible is True


def test_on_settings_delegates_to_settings_gui(monkeypatch):
    show_calls = []
    monkeypatch.setitem(
        sys.modules,
        "src.settings_gui",
        SimpleNamespace(show_settings=lambda: show_calls.append(True)),
    )

    tray = TrayManager()
    tray._on_settings()
    tray._on_settings()

    assert show_calls == [True, True]


def test_cancel_runs_on_background_thread_only_when_enabled(monkeypatch):
    from src import tray as tray_module

    calls = []
    enabled = [False]
    threads = []
    monkeypatch.setattr(
        tray_module.threading,
        "Thread",
        lambda **kwargs: SimpleNamespace(start=lambda: threads.append(kwargs)),
    )
    tray = TrayManager(
        on_cancel_callback=lambda session: calls.append(session),
        get_cancel_session_callback=lambda: 7 if enabled[0] else None,
    )
    tray._on_cancel()
    assert threads == []
    enabled[0] = True
    assert tray._can_cancel() is True
    tray._on_cancel()
    assert calls == []
    assert threads[0]["daemon"] is True
    threads[0]["target"](*threads[0]["args"])
    assert calls == [7]


def test_tray_background_cancel_failure_omits_exception_contents(capsys):
    def fail(_session):
        raise ValueError("private transcript")

    TrayManager(on_cancel_callback=fail)._run_cancel(7)
    error = capsys.readouterr().out
    assert "ValueError" in error
    assert "private transcript" not in error


def test_tray_cancel_captures_session_before_background_dispatch(monkeypatch):
    from src import tray as tray_module

    session = [7]
    threads = []
    calls = []
    monkeypatch.setattr(
        tray_module.threading,
        "Thread",
        lambda **kw: SimpleNamespace(start=lambda: threads.append(kw)),
    )
    tray = TrayManager(
        on_cancel_callback=calls.append,
        get_cancel_session_callback=lambda: session[0],
    )
    tray._on_cancel()
    session[0] = 8
    threads[0]["target"](*threads[0]["args"])
    assert calls == [7]
    session[0] = None
    tray._on_cancel()
    assert len(threads) == 1


def test_retry_last_copy_tracks_pending_copy_and_binds_each_menu_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MenuItem:
        def __init__(self, text: str, action: Callable[[], None], **kwargs: object):
            self.text = text
            self.action = action

        def __call__(self, icon: object) -> None:
            self.action()

    monkeypatch.setitem(
        sys.modules,
        "pystray",
        SimpleNamespace(
            Menu=SimpleNamespace(SEPARATOR=SimpleNamespace(text="-")),
            MenuItem=MenuItem,
        ),
    )
    pending: int | None = None
    calls: list[int] = []
    tray = TrayManager(get_pending_copy=lambda: pending, on_retry_copy=calls.append)

    def retry_actions() -> list[Callable[[object], None]]:
        return [item for item in tray._menu_items() if item.text == "Retry last copy"]

    assert retry_actions() == []
    pending = 7
    (first_retry,) = retry_actions()
    pending = 8
    (second_retry,) = retry_actions()
    first_retry(None)
    second_retry(None)
    assert calls == [7, 8]
    pending = None
    assert retry_actions() == []


@pytest.mark.parametrize("restarting", [True, False])
def test_restart_to_update_stops_tray_only_when_restart_begins(restarting):
    stopped = []
    tray = TrayManager(on_update_callback=lambda: restarting)

    tray._on_update(SimpleNamespace(stop=lambda: stopped.append(True)), Mock())

    assert stopped == ([True] if restarting else [])


def test_restart_to_update_is_hidden_until_a_release_downloads(monkeypatch):
    from src import tray as tray_module

    pending = [None]
    monkeypatch.setattr(tray_module.updater, "pending_update", lambda: pending[0])
    tray = TrayManager(on_update_callback=lambda: True)

    assert tray._has_update() is False
    pending[0] = object()
    assert tray._has_update() is True
