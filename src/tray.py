"""
System tray management for murmur.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from PIL import Image

from . import diagnostics, updater
from .assets import get_logo_path
from .config import get_config

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pystray import Icon, MenuItem


class TrayManager:
    """
    Manages the system tray icon and menu for murmur.
    """

    def __init__(
        self,
        on_exit_callback: Callable[[], None] | None = None,
        on_cancel_callback: Callable[[int], None] | None = None,
        get_cancel_session_callback: Callable[[], int | None] | None = None,
        on_update_callback: Callable[[], bool] | None = None,
        can_update_callback: Callable[[], bool] | None = None,
        get_pending_copy: Callable[[], int | None] | None = None,
        on_retry_copy: Callable[[int], None] | None = None,
    ) -> None:
        self.config = get_config()
        self.on_exit_callback = on_exit_callback
        self.on_cancel_callback = on_cancel_callback
        self.get_cancel_session_callback = get_cancel_session_callback
        self.on_update_callback = on_update_callback
        self.can_update_callback = can_update_callback
        self.get_pending_copy = get_pending_copy
        self.on_retry_copy = on_retry_copy
        self.icon: Icon | None = None
        self._status_text = "Ready"
        self._retry_result = ""
        self._settings_lock = threading.Lock()
        self._stop_requested = threading.Event()

    def _create_image(self) -> Image.Image:
        """Load and prepare the tray icon image."""
        logo_path = get_logo_path()
        if logo_path:
            try:
                image = Image.open(logo_path)
                # Resize for tray (usually 16x16 or 32x32, but Pillow handles scaling)
                return image.resize((64, 64), Image.Resampling.LANCZOS)
            except Exception as e:
                diagnostics.warning("Failed to load tray icon.", exception=e)

        # Fallback: Create a simple colored square if no image found
        return Image.new("RGB", (64, 64), color=(73, 109, 137))

    def set_status(self, status: str) -> None:
        """Update the status text in the tray menu."""
        self._status_text = status
        self._retry_result = ""
        self.refresh_menu()

    def show_retry_result(self, copied: bool) -> None:
        """Keep dictation status visible alongside the most recent retry outcome."""
        self._retry_result = (
            "Last copy retry succeeded" if copied else "Last copy retry failed"
        )
        self.refresh_menu()

    def refresh_menu(self) -> None:
        """Re-evaluate menu labels and item states, e.g. after an update downloads."""
        if self.icon:
            try:
                self.icon.update_menu()
            except Exception as exc:
                # A stale tray must not interrupt clipboard delivery.
                diagnostics.warning("Tray refresh failed.", exception=exc)

    def _on_settings(self) -> None:
        """Open the settings window."""
        with self._settings_lock:
            from .settings_gui import show_settings

            show_settings()

    def _on_exit(self, icon: Icon, item: MenuItem) -> None:
        """Handle exit from tray menu."""
        if self.on_exit_callback:
            self.on_exit_callback()
        icon.stop()

    def _has_update(self, item: MenuItem | None = None) -> bool:
        return self.on_update_callback is not None and (
            updater.pending_update() is not None
        )

    def _can_update(self, item: MenuItem | None = None) -> bool:
        try:
            return bool(self.can_update_callback and self.can_update_callback())
        except Exception as exc:
            diagnostics.warning("Tray update status unavailable.", exception=exc)
            return False

    def _on_update(self, icon: Icon, item: MenuItem) -> None:
        """Restart into the downloaded release; murmur keeps running if refused."""
        if self.on_update_callback is None:
            return
        try:
            restarting = self.on_update_callback()
        except Exception as exc:
            diagnostics.warning("Tray update failed.", exception=exc)
            return
        if restarting:
            icon.stop()

    def _can_cancel(self, item: MenuItem | None = None) -> bool:
        try:
            return bool(
                self.on_cancel_callback
                and self.get_cancel_session_callback
                and self.get_cancel_session_callback() is not None
            )
        except Exception as exc:
            diagnostics.warning("Tray cancellation status unavailable.", exception=exc)
            return False

    def _on_cancel(
        self, icon: Icon | None = None, item: MenuItem | None = None
    ) -> None:
        try:
            if not self.on_cancel_callback or not self.get_cancel_session_callback:
                return
            session = self.get_cancel_session_callback()
            if session is not None:
                threading.Thread(
                    target=self._run_cancel, args=(session,), daemon=True
                ).start()
        except Exception as exc:
            diagnostics.warning("Tray cancellation failed.", exception=exc)

    def _run_cancel(self, session: int) -> None:
        try:
            if self.on_cancel_callback is not None:
                self.on_cancel_callback(session)
        except Exception as exc:
            diagnostics.warning("Tray cancellation failed.", exception=exc)

    def _menu_items(self) -> Iterator[MenuItem]:
        from pystray import Menu, MenuItem

        yield MenuItem(
            lambda text: f"Status: {self._status_text}",
            lambda: None,
            enabled=False,
        )
        if self._retry_result:
            yield MenuItem(self._retry_result, lambda: None, enabled=False)
        yield Menu.SEPARATOR
        yield MenuItem("Cancel dictation", self._on_cancel, enabled=self._can_cancel)
        pending = self._pending_copy()
        if pending is not None:
            # Bind this menu's copy ID even if another dictation fails later.
            yield MenuItem("Retry last copy", lambda: self._retry_copy(pending))
        yield MenuItem(
            "Restart to update",
            self._on_update,
            enabled=self._can_update,
            visible=self._has_update,
        )
        yield MenuItem("Settings", self._on_settings)
        yield MenuItem("Exit", self._on_exit)

    def _pending_copy(self) -> int | None:
        try:
            if self.get_pending_copy and self.on_retry_copy:
                return self.get_pending_copy()
        except Exception as exc:
            diagnostics.warning("Tray copy status unavailable.", exception=exc)
        return None

    def _retry_copy(self, pending: int) -> None:
        try:
            if self.on_retry_copy:
                self.on_retry_copy(pending)
        except Exception as exc:
            diagnostics.warning("Tray copy retry failed.", exception=exc)

    def run(self) -> None:
        """Start the system tray icon loop."""
        if self._stop_requested.is_set():
            return
        try:
            import pystray
        except Exception as exc:
            diagnostics.warning("Tray unavailable.", exception=exc)
            self.icon = None
            return

        try:
            menu = pystray.Menu(self._menu_items)

            self.icon = pystray.Icon("murmur", self._create_image(), "murmur", menu)
            self.icon.run(setup=self._on_ready)
        except Exception as exc:
            diagnostics.warning("Tray unavailable.", exception=exc)
            self.icon = None

    def _on_ready(self, icon: Icon) -> None:
        """Show the icon and honor shutdown requested before backend readiness."""
        icon.visible = True
        if self._stop_requested.is_set():
            icon.stop()

    def stop(self) -> None:
        """Stop the tray icon."""
        self._stop_requested.set()
        if self.icon:
            self.icon.stop()
