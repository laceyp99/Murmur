"""
System tray management for murmur.
"""

import threading

from PIL import Image

from . import diagnostics, updater
from .assets import get_logo_path
from .config import get_config


class TrayManager:
    """
    Manages the system tray icon and menu for murmur.
    """

    def __init__(
        self,
        on_exit_callback=None,
        on_cancel_callback=None,
        get_cancel_session_callback=None,
        on_update_callback=None,
        can_update_callback=None,
    ):
        self.config = get_config()
        self.on_exit_callback = on_exit_callback
        self.on_cancel_callback = on_cancel_callback
        self.get_cancel_session_callback = get_cancel_session_callback
        self.on_update_callback = on_update_callback
        self.can_update_callback = can_update_callback
        self.icon = None
        self._status_text = "Ready"
        self._settings_lock = threading.Lock()
        self._stop_requested = threading.Event()

    def _create_image(self):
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

    def set_status(self, status: str):
        """Update the status text in the tray menu."""
        self._status_text = status
        self.refresh_menu()

    def refresh_menu(self):
        """Re-evaluate menu labels and item states, e.g. after an update downloads."""
        if self.icon:
            self.icon.update_menu()

    def _on_settings(self):
        """Open the settings window."""
        with self._settings_lock:
            from .settings_gui import show_settings

            show_settings()

    def _on_exit(self, icon, item):
        """Handle exit from tray menu."""
        if self.on_exit_callback:
            self.on_exit_callback()
        icon.stop()

    def _has_update(self, item=None):
        return self.on_update_callback is not None and (
            updater.pending_update() is not None
        )

    def _can_update(self, item=None):
        try:
            return bool(self.can_update_callback and self.can_update_callback())
        except Exception as exc:
            diagnostics.warning("Tray update status unavailable.", exception=exc)
            return False

    def _on_update(self, icon, item):
        """Restart into the downloaded release; murmur keeps running if refused."""
        try:
            restarting = self.on_update_callback()  # ty: ignore[not-callable]
        except Exception as exc:
            diagnostics.warning("Tray update failed.", exception=exc)
            return
        if restarting:
            icon.stop()

    def _can_cancel(self, item=None):
        try:
            return bool(
                self.on_cancel_callback
                and self.get_cancel_session_callback
                and self.get_cancel_session_callback() is not None
            )
        except Exception as exc:
            diagnostics.warning("Tray cancellation status unavailable.", exception=exc)
            return False

    def _on_cancel(self, icon=None, item=None):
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

    def _run_cancel(self, session):
        try:
            self.on_cancel_callback(session)  # ty: ignore[not-callable]
        except Exception as exc:
            diagnostics.warning("Tray cancellation failed.", exception=exc)

    def run(self):
        """Start the system tray icon loop."""
        if self._stop_requested.is_set():
            return
        try:
            import pystray
            from pystray import MenuItem
        except Exception as exc:
            diagnostics.warning("Tray unavailable.", exception=exc)
            self.icon = None
            return

        try:
            menu = pystray.Menu(
                MenuItem(
                    lambda text: f"Status: {self._status_text}",
                    lambda: None,
                    enabled=False,
                ),
                pystray.Menu.SEPARATOR,
                MenuItem("Cancel dictation", self._on_cancel, enabled=self._can_cancel),
                MenuItem(
                    "Restart to update",
                    self._on_update,
                    enabled=self._can_update,
                    visible=self._has_update,
                ),
                MenuItem("Settings", self._on_settings),
                MenuItem("Exit", self._on_exit),
            )

            self.icon = pystray.Icon("murmur", self._create_image(), "murmur", menu)
            self.icon.run(setup=self._on_ready)
        except Exception as exc:
            diagnostics.warning("Tray unavailable.", exception=exc)
            self.icon = None

    def _on_ready(self, icon):
        """Show the icon and honor shutdown requested before backend readiness."""
        icon.visible = True
        if self._stop_requested.is_set():
            icon.stop()

    def stop(self):
        """Stop the tray icon."""
        self._stop_requested.set()
        if self.icon:
            self.icon.stop()
