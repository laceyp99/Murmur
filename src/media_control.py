"""
Windows media playback control using Global System Media Transport Controls (GSMTC).
Allows pausing/resuming system media (Spotify, YouTube, VLC, etc.) during recording.
"""

import asyncio
import threading
from collections.abc import Callable, Coroutine
from importlib.util import find_spec
from typing import TYPE_CHECKING

from . import diagnostics

if TYPE_CHECKING:
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSession as MediaSession,
    )

# Measured calls finish in under 50 ms, even with Whisper busy on the CPU.
# Stop resumes beside finalization, but a hung call still delays the next
# recording and Exit; keep this short while leaving wide headroom.
DEFAULT_TIMEOUT_SECONDS = 2.0


class MediaController:
    """
    Controller for Windows Global System Media Transport Controls.

    Provides methods to check playback status and pause/play system media.
    Gracefully handles cases where WinRT is unavailable (older Windows versions).
    """

    def __init__(self, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self._available: bool | None = None
        self._timeout = timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_lock = threading.Lock()

    def is_available(self) -> bool:
        """
        Check if media control is available on this system.

        Returns:
            True if WinRT media control APIs are available, False otherwise.
        """
        if self._available is not None:
            return self._available

        try:
            self._available = find_spec("winrt.windows.media.control") is not None
            if not self._available:
                diagnostics.debug("Media control: WinRT not available.")
        except Exception as e:
            diagnostics.warning("Media control: WinRT not available.", exception=e)
            self._available = False

        return self._available

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        """Start the shared media event loop on first use."""
        with self._loop_lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                # Daemon, so a stuck provider call cannot keep Murmur alive at exit.
                threading.Thread(
                    target=loop.run_forever, name="media-control", daemon=True
                ).start()
                self._loop = loop
            return self._loop

    def _run_async[T](
        self, coro_func: Callable[[], Coroutine[object, object, T]]
    ) -> T | None:
        """
        Run an async coroutine function on the shared media loop and wait for it.

        On timeout the task is cancelled so it stops occupying the loop. The
        WinRT operation itself may still finish later, since the media
        session manager ignores cancellation.

        Args:
            coro_func: A callable that returns a coroutine (not the coroutine itself)
        """
        future = asyncio.run_coroutine_threadsafe(coro_func(), self._get_loop())
        try:
            return future.result(timeout=self._timeout)
        except TimeoutError:
            future.cancel()
            diagnostics.warning("Media operation timed out.", duration_s=self._timeout)
            return None
        except Exception as e:
            diagnostics.warning("Media control: Operation failed.", exception=e)
            return None

    async def _is_media_playing_async(self) -> bool:
        """
        Async check if any media is currently playing.

        Returns:
            True if media is playing, False otherwise.
        """
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager as MediaManager,
        )
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
        )

        try:
            # Get a fresh manager each time to avoid stale state
            manager = await MediaManager.request_async()
            if manager is None:
                diagnostics.debug("Media control: Session manager unavailable.")
                return False

            session = manager.get_current_session()
            if session is None:
                diagnostics.debug("Media control: No active media session.")
                return False

            playback_info = session.get_playback_info()
            if playback_info is None:
                diagnostics.debug("Media control: No playback info available.")
                return False

            status = playback_info.playback_status
            return status == PlaybackStatus.PLAYING

        except Exception as e:
            diagnostics.warning(
                "Media control: Error checking playback status.", exception=e
            )
            return False

    async def _pause_async(self) -> str | None:
        """
        Async pause the current media session.

        Returns:
            The paused session's source app id, or None if pause failed.
        """
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager as MediaManager,
        )

        try:
            manager = await MediaManager.request_async()
            if manager is None:
                diagnostics.debug("Media control: Session manager unavailable.")
                return None

            session = manager.get_current_session()
            if session is None:
                diagnostics.debug("Media control: No session to pause.")
                return None

            source_id = session.source_app_user_model_id
            if not await session.try_pause_async():
                return None
            return source_id

        except Exception as e:
            diagnostics.warning("Media control: Error pausing.", exception=e)
            return None

    async def _play_async(self, source_id: str) -> bool:
        """
        Async resume the paused session from the given source app.

        Among sessions from that app, prefers a paused one, then the current
        one. Status only ranks matches, since an app may not report PAUSED yet
        right after a pause. Leaves other apps alone and does nothing if that
        app is gone.

        Returns:
            False if the manager is unavailable or the matching resume failed.
        """
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager as MediaManager,
        )
        from winrt.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
        )

        try:
            manager = await MediaManager.request_async()
            if manager is None:
                diagnostics.debug("Media control: Session manager unavailable.")
                return False

            current = manager.get_current_session()
            sessions = [current] if current is not None else []
            sessions.extend(manager.get_sessions())
            matches = [s for s in sessions if s.source_app_user_model_id == source_id]
            if not matches:
                diagnostics.debug(
                    "Media control: Paused session is no longer available."
                )
                return True

            def is_paused(session: "MediaSession") -> bool:
                playback_info = session.get_playback_info()
                return (
                    playback_info is not None
                    and playback_info.playback_status == PlaybackStatus.PAUSED
                )

            target = next((s for s in matches if is_paused(s)), matches[0])
            result = await target.try_play_async()
            diagnostics.debug("Media resume attempted.", success=result)
            return result

        except Exception as e:
            diagnostics.warning("Media control: Error playing.", exception=e)
            return False

    def is_media_playing(self) -> bool:
        """
        Check if any media is currently playing.

        Returns:
            True if media is playing, False otherwise or if unavailable.
        """
        if not self.is_available():
            return False

        try:
            result = self._run_async(self._is_media_playing_async)
            return result if result is not None else False
        except Exception as e:
            diagnostics.warning("Media control: Playback check failed.", exception=e)
            return False

    def pause(self) -> str | None:
        """
        Pause the current media session.

        Returns:
            The paused session's source app id, or None if pause failed.
        """
        if not self.is_available():
            return None

        try:
            return self._run_async(self._pause_async)
        except Exception as e:
            diagnostics.warning("Media control: Pause failed.", exception=e)
            return None

    def play(self, source_id: str) -> bool:
        """
        Resume the session that pause() returned, without starting other apps.

        Returns:
            False if the resume request failed, True otherwise.
        """
        if not self.is_available():
            return False

        try:
            result = self._run_async(lambda: self._play_async(source_id))
            return result if result is not None else False
        except Exception as e:
            diagnostics.warning("Media control: Resume failed.", exception=e)
            return False


# Global instance for convenience
_media_controller: MediaController | None = None


def get_media_controller() -> MediaController:
    """Get the global MediaController instance."""
    global _media_controller
    if _media_controller is None:
        _media_controller = MediaController()
    return _media_controller
