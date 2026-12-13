"""
Data logging module for murmur.
Logs audio recordings and transcriptions for fine-tuning datasets.
"""

import json
import shutil
import threading
import wave
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import diagnostics
from .audio import AudioData
from .config import get_config, get_training_data_dir
from .llm_postprocess import CLEANUP_VERSION, CleanupStatus


@dataclass
class TranscriptionLog:
    """One fine-tuning row: Ollama cleanup input, output, and labels.

    Timing and performance data live in usage statistics, joined by session_id.
    """

    session_id: str | None
    audio_file: str
    cleanup_input: str
    transcription: str
    cleanup_status: CleanupStatus
    cleanup_model: str | None
    cleanup_version: str | None


@dataclass(frozen=True)
class TrainingDataStorageSummary:
    """Approximate local storage used by logged training data."""

    file_count: int
    total_bytes: int


class DataLogger:
    """
    Logs audio recordings and transcriptions for training data collection.

    Saves:
    - Audio files as WAV format
    - Transcription metadata as JSON
    """

    def __init__(self, log_dir: Path | None = None) -> None:
        self.config = get_config()

        if log_dir is None:
            log_dir = get_training_data_dir()

        self.log_dir = Path(log_dir)
        self.audio_dir = self.log_dir / "audio"
        self.metadata_file = self.log_dir / "transcriptions.jsonl"

        self._enabled = self.config.enable_logging
        # Shared by log(), set_enabled(), and purge_all() so a write that passed
        # the enabled check finishes before a disable or purge returns.
        self._lock = threading.Lock()

    def log(
        self,
        audio_data: AudioData,
        transcription: str,
        *,
        cleanup_input: str = "",
        cleanup_status: CleanupStatus = "off",
        cleanup_model: str | None = None,
        session_id: str | None = None,
    ) -> TranscriptionLog | None:
        """
        Log an audio recording and its transcription.

        Args:
            audio_data: The recorded audio data
            transcription: The final transcription text
            cleanup_input: Text after local cleanup; Ollama's input when it ran
            cleanup_status: The llm_cleanup outcome, using usage statistics names
            cleanup_model: Model of the Ollama client that handled cleanup, if any
            session_id: Usage statistics session, or None when statistics are off

        Returns:
            TranscriptionLog entry if successful, None otherwise
        """
        if not transcription.strip():
            return None

        with self._lock:
            if not self._enabled:
                return None

            cleanup_version = CLEANUP_VERSION if cleanup_status != "off" else None

            try:
                self.audio_dir.mkdir(parents=True, exist_ok=True)

                # Generate timestamp-based filename
                timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
                audio_filename = f"{timestamp}.wav"
                audio_path = self.audio_dir / audio_filename

                # Save audio as WAV
                self._save_wav(audio_path, audio_data)

                # Create log entry
                log_entry = TranscriptionLog(
                    session_id=session_id,
                    audio_file=audio_filename,
                    cleanup_input=cleanup_input,
                    transcription=transcription,
                    cleanup_status=cleanup_status,
                    cleanup_model=cleanup_model,
                    cleanup_version=cleanup_version,
                )

                # Append to JSONL file
                with self.metadata_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(log_entry), ensure_ascii=False) + "\n")

                diagnostics.debug("Training data saved.")
                return log_entry

            except Exception as e:
                diagnostics.warning("Failed to save training data.", exception=e)
                return None

    def _save_wav(self, path: Path, audio_data: AudioData) -> None:
        """Save audio data as a WAV file."""
        # Convert float32 [-1, 1] to int16
        audio_int16 = (audio_data.audio * 32767).astype(np.int16)

        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(audio_data.sample_rate)
            wav_file.writeframes(audio_int16.tobytes())

    def is_enabled(self) -> bool:
        """Check if logging is enabled."""
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable logging, waiting for any in-progress write."""
        with self._lock:
            self._enabled = enabled

    def get_log_directory(self) -> Path:
        """Get the logging directory path."""
        return self.log_dir

    def purge_all(self) -> int:
        """Delete all logged training data and return the number of files removed.

        Waits for any in-progress write, so that write is deleted too.
        """
        with self._lock:
            removed_files = 0

            if self.audio_dir.exists():
                removed_files += sum(
                    1 for path in self.audio_dir.rglob("*") if path.is_file()
                )
                shutil.rmtree(self.audio_dir)

            if self.metadata_file.exists():
                self.metadata_file.unlink()
                removed_files += 1

            if self.log_dir.exists() and not any(self.log_dir.iterdir()):
                self.log_dir.rmdir()

            return removed_files

    def get_storage_summary(self) -> TrainingDataStorageSummary:
        """Return file count and total bytes for existing logged training data."""
        if not self.log_dir.exists():
            return TrainingDataStorageSummary(file_count=0, total_bytes=0)

        file_count = 0
        total_bytes = 0
        summary_targets = []
        if self.audio_dir.exists():
            summary_targets.extend(path for path in self.audio_dir.rglob("*"))
        summary_targets.append(self.metadata_file)

        for path in summary_targets:
            if not path.exists() or not path.is_file():
                continue
            file_count += 1
            try:
                total_bytes += path.stat().st_size
            except OSError:
                continue

        return TrainingDataStorageSummary(
            file_count=file_count,
            total_bytes=total_bytes,
        )

    def get_entry_count(self) -> int:
        """Get the number of logged entries."""
        if not self.metadata_file.exists():
            return 0

        with self.metadata_file.open(encoding="utf-8") as f:
            return sum(1 for _ in f)

    def get_total_duration(self) -> float:
        """Get total duration of logged audio in seconds."""
        if not self.metadata_file.exists():
            return 0.0

        total = 0.0
        with self.metadata_file.open(encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    total += entry.get("duration", 0.0)
                except json.JSONDecodeError:
                    continue

        return total


# Global logger instance
_logger: DataLogger | None = None


def get_logger() -> DataLogger:
    """Get the global data logger instance."""
    global _logger
    if _logger is None:
        _logger = DataLogger()
    return _logger
