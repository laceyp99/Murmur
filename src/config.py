"""
Configuration management for murmur.
"""

import contextlib
import json
import math
import os
import shutil
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

APP_DIR_NAME = "murmur"

DEFAULT_OLLAMA_MODEL_NAME = "qwen3.5:4b"
# A warm model replies in one or two seconds; long dictations can take longer.
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 15
MIN_OLLAMA_TIMEOUT_SECONDS = 5


DEFAULT_CONFIG = {
    "hotkey": "ctrl+shift+space",
    "model": "small",
    "device": "cuda",
    "microphone": None,
    "language": None,
    "sample_rate": 16000,
    "vad_aggressiveness": 1,
    "vad_padding_ms": 220,
    "vad_silence_duration_ms": 400,
    "max_recording_duration": 300,
    "enable_logging": False,
    "diagnostic_logging": False,
    "diagnostic_debug": False,
    "enable_statistics": True,
    "show_recording_overlay": True,
    "start_with_windows": True,
    "pause_media_while_recording": True,
    "keep_microphone_ready": False,
    "logging_consent_updated_at": None,
    "logging_consent_source": None,
    # Ollama LLM post-processor configuration
    "ollama_enabled": True,
    "ollama_endpoint": "http://localhost:11434",
    "ollama_model_name": DEFAULT_OLLAMA_MODEL_NAME,
    "ollama_timeout_seconds": DEFAULT_OLLAMA_TIMEOUT_SECONDS,
    "ollama_preload_model": True,
    # Names of the person dictating; cleanup drops greetings the model invents to them.
    "speaker_names": ["Pat"],
}

_BOOLEAN_KEYS = {
    "enable_statistics",
    "enable_logging",
    "diagnostic_logging",
    "diagnostic_debug",
    "show_recording_overlay",
    "start_with_windows",
    "pause_media_while_recording",
    "keep_microphone_ready",
    "ollama_enabled",
    "ollama_preload_model",
}
_STRING_KEYS = {"hotkey", "model", "device", "ollama_endpoint", "ollama_model_name"}
_OPTIONAL_STRING_KEYS = {
    "language",
    "logging_consent_updated_at",
    "logging_consent_source",
}
_INTEGER_RANGES = {
    # Sounddevice rates span legacy telephony through high-resolution audio.
    "sample_rate": (8000, 96000),
    "vad_aggressiveness": (0, 3),
    "vad_padding_ms": (50, 800),
    "vad_silence_duration_ms": (100, 1500),
    "ollama_timeout_seconds": (MIN_OLLAMA_TIMEOUT_SECONDS, 300),
}
# Match the settings UI's hard recording limit to keep retained audio bounded.
_NUMBER_RANGES = {"max_recording_duration": (30, 1800)}


def _valid_config_value(key: str, value: Any, *, ollama_enabled: bool) -> bool:
    """Check persisted values without coercing strings, booleans, or numbers."""
    if key in _BOOLEAN_KEYS:
        return type(value) is bool
    if key in _STRING_KEYS:
        allow_blank = not ollama_enabled and key in {
            "ollama_endpoint",
            "ollama_model_name",
        }
        return isinstance(value, str) and (allow_blank or bool(value.strip()))
    if key in _OPTIONAL_STRING_KEYS:
        return value is None or isinstance(value, str)
    if key == "speaker_names":
        return isinstance(value, list) and all(isinstance(name, str) for name in value)
    if key == "microphone":
        return value is None or (
            isinstance(value, dict)
            and set(value) == {"name", "hostapi"}
            and all(
                isinstance(value[field], str) and value[field].strip()
                for field in value
            )
        )
    if key in _INTEGER_RANGES:
        low, high = _INTEGER_RANGES[key]
        return type(value) is int and low <= value <= high
    if key in _NUMBER_RANGES:
        low, high = _NUMBER_RANGES[key]
        if type(value) not in (int, float) or not low <= value <= high:
            return False
        return type(value) is int or math.isfinite(value)
    return True


# Global config instance
_config_instance = None


def _setting_label(key: str) -> str:
    """Return the label Settings shows for a config key."""
    from .settings_schema import SETTINGS_BY_KEY

    setting = SETTINGS_BY_KEY.get(key)
    label = setting.label if setting else key.replace("_", " ").capitalize()
    label = label.removeprefix("Enable ")
    return label[0].upper() + label[1:]


def _format_setting_value(key: str, value: Any) -> str:
    """Format a valid setting value the way a person would read it."""
    if type(value) is bool:
        return "on" if value else "off"
    if value is None:
        return "not set"
    if isinstance(value, list):
        return ", ".join(value) or "none"
    if key == "sample_rate":
        return f"{value:,} Hz"
    if key.endswith("_ms"):
        return f"{value} ms"
    if key in {"max_recording_duration", "ollama_timeout_seconds"}:
        return f"{value} seconds"
    return str(value)


def _format_saved_value(value: Any) -> str:
    """Show a rejected saved value briefly, whatever its type."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= 40 else f"{text[:39]}…"


@dataclass(frozen=True)
class SettingRepair:
    """One setting murmur replaced at startup."""

    label: str
    saved: str
    now: str
    reason: str = "was invalid"


@dataclass
class StartupNotice:
    """What murmur changed in the saved settings at startup, for the Settings banner."""

    repairs: list[SettingRepair] = field(default_factory=list)
    backup_name: str | None = None
    restored_defaults: bool = False

    @property
    def title(self) -> str:
        if self.restored_defaults:
            return "Settings restored to defaults"
        if len(self.repairs) == 1:
            return f"{self.repairs[0].label} reset"
        return f"{len(self.repairs)} settings repaired"

    @property
    def summary(self) -> str:
        if self.restored_defaults:
            return "The saved settings file couldn't be read."
        if len(self.repairs) == 1:
            repair = self.repairs[0]
            return f"'{repair.saved}' {repair.reason}, now {repair.now}"
        labels = [repair.label for repair in self.repairs]
        if len(labels) > 3:
            return ", ".join(labels[:3]) + f" and {len(labels) - 3} more"
        return ", ".join(labels)

    @property
    def has_details(self) -> bool:
        """Details add something only for several repairs or a backup file."""
        return (
            self.restored_defaults
            or len(self.repairs) > 1
            or self.backup_name is not None
        )

    def describe(self) -> str:
        """Plain-text version for the console."""
        lines = [f"{self.title}: {self.summary}."]
        lines += [
            f"{repair.label}: '{repair.saved}' {repair.reason}, now {repair.now}."
            for repair in self.repairs
            if len(self.repairs) > 1
        ]
        if self.backup_name:
            lines.append(f"Original file backed up as {self.backup_name}.")
        return "\n".join(lines)


class ConfigError(RuntimeError):
    """Raised when murmur cannot read or write its config safely."""


def get_app_data_dir() -> Path:
    """Get the canonical murmur AppData directory."""
    return Path(os.environ.get("APPDATA", ".")) / APP_DIR_NAME


def get_training_data_dir() -> Path:
    """Get the canonical training data directory."""
    return get_app_data_dir() / "training_data"


def get_statistics_db_path() -> Path:
    """Get the account-wide statistics database, independent of training data."""
    return get_app_data_dir() / "statistics.sqlite3"


class Config:
    """Manages application configuration."""

    def __init__(self):
        self.config_dir = get_app_data_dir()
        self.config_file = self.config_dir / "config.json"
        self._lock = threading.RLock()
        self._config: dict[str, Any] = {}
        self._startup_notice: StartupNotice | None = None
        self._load()

    def _make_corrupt_backup_path(self) -> Path:
        """Build a unique backup path for an invalid config file."""
        while True:
            suffix = datetime.now().astimezone().strftime("%Y%m%d%H%M%S%f")
            backup_file = self.config_dir / f"config.corrupt-{suffix}.json"
            if not backup_file.exists():
                return backup_file

    def _recover_from_invalid_file(self) -> None:
        """Preserve the invalid config file and replace it with defaults."""
        backup_file = self._make_corrupt_backup_path()

        try:
            shutil.copyfile(self.config_file, backup_file)
        except OSError as exc:
            raise ConfigError("Failed to preserve corrupt config file") from exc

        self._config = DEFAULT_CONFIG.copy()
        self._save_config(self._config)
        self._startup_notice = StartupNotice(
            backup_name=backup_file.name, restored_defaults=True
        )

    def _save_config(self, config_data: dict[str, Any]) -> None:
        """Write config data atomically to disk."""
        with self._lock:
            temp_file = self.config_dir / f"config.{os.getpid()}.tmp"

            try:
                with temp_file.open("w", encoding="utf-8") as file_handle:
                    json.dump(config_data, file_handle, indent=2)
                temp_file.replace(self.config_file)
            except OSError as exc:
                with contextlib.suppress(OSError):
                    temp_file.unlink(missing_ok=True)
                raise ConfigError("Failed to write config file") from exc

    def _load(self):
        """Load configuration from file or create default."""
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        """Load configuration while the caller holds the config lock."""
        try:
            self.config_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigError("Failed to create config directory") from exc

        if not self.config_file.exists():
            self._config = DEFAULT_CONFIG.copy()
            self._save_config(self._config)
            return

        try:
            with self.config_file.open(encoding="utf-8") as file_handle:
                loaded_config = json.load(file_handle)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._recover_from_invalid_file()
            return
        except OSError as exc:
            raise ConfigError("Failed to read config file") from exc

        if not isinstance(loaded_config, Mapping):
            self._recover_from_invalid_file()
            return

        self._config = DEFAULT_CONFIG.copy()
        persisted = dict(loaded_config)
        ollama_enabled = persisted.get("ollama_enabled", True) is True
        invalid_keys = [
            key
            for key, value in persisted.items()
            if key in DEFAULT_CONFIG
            and not _valid_config_value(key, value, ollama_enabled=ollama_enabled)
        ]
        if invalid_keys:
            backup_file = self._make_corrupt_backup_path()
            try:
                shutil.copyfile(self.config_file, backup_file)
            except OSError as exc:
                raise ConfigError("Failed to preserve invalid config file") from exc
            for key, value in persisted.items():
                if key not in invalid_keys:
                    self._config[key] = value
            if "ollama_enabled" in invalid_keys:
                self._config["ollama_enabled"] = False
            if "enable_statistics" in invalid_keys:
                self._config["enable_statistics"] = False
            self._save_config(self._config)
            self._startup_notice = StartupNotice(
                repairs=[
                    SettingRepair(
                        label=_setting_label(key),
                        saved=_format_saved_value(persisted[key]),
                        now=_format_setting_value(key, self._config[key]),
                    )
                    for key in sorted(invalid_keys)
                ],
                backup_name=backup_file.name,
            )
            return
        self._config.update(persisted)

    def _save(self):
        """Save configuration to file."""
        with self._lock:
            self._save_config(self._config)

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value."""
        with self._lock:
            return self._config.get(key, default)

    def set(self, key: str, value: Any):
        """Set a configuration value and save."""
        self.update({key: value})

    def update(self, values: Mapping[str, Any]) -> None:
        """Update multiple configuration values and save them atomically."""
        with self._lock:
            updated_config = self._config.copy()
            updated_config.update(dict(values))
            self._save_config(updated_config)
            self._config = updated_config

    def get_all(self) -> dict[str, Any]:
        """Get all configuration values."""
        with self._lock:
            return self._config.copy()

    def consume_startup_notice(self) -> StartupNotice | None:
        """Return and clear any startup notice generated during config load."""
        with self._lock:
            notice = self._startup_notice
            self._startup_notice = None
            return notice

    def add_setting_repair(
        self, key: str, saved: str, now: str, reason: str = "was invalid"
    ) -> None:
        """Add a repair made after load, such as a hotkey reset, to the banner."""
        repair = SettingRepair(_setting_label(key), saved, now, reason)
        with self._lock:
            if self._startup_notice is None:
                self._startup_notice = StartupNotice()
            self._startup_notice.repairs.append(repair)

    def get_startup_notice(self) -> StartupNotice | None:
        """Keep a recovery notice available for Settings until it is dismissed."""
        with self._lock:
            return self._startup_notice

    @property
    def hotkey(self) -> str:
        """Get the hotkey setting."""
        return self.get("hotkey", "ctrl+shift+space")

    @property
    def model_name(self) -> str:
        """Get the model name setting."""
        return self.get("model", "small")

    @property
    def language(self) -> str | None:
        """Get the language setting."""
        return self.get("language", None)

    @property
    def device(self) -> str:
        """Get the device setting (cuda or cpu)."""
        return self.get("device", "cuda")

    @property
    def microphone(self) -> dict[str, str] | None:
        """Get the preferred input device, or None for the system default."""
        return self.get("microphone")

    @property
    def sample_rate(self) -> int:
        """Get the sample rate setting."""
        return self.get("sample_rate", 16000)

    @property
    def vad_aggressiveness(self) -> int:
        """Get the WebRTC VAD aggressiveness setting."""
        return self.get("vad_aggressiveness", 1)

    @property
    def vad_padding_ms(self) -> int:
        """Get the user-facing VAD end-padding anchor in milliseconds."""
        return self.get("vad_padding_ms", 220)

    @property
    def vad_silence_duration_ms(self) -> int:
        """Get the silence duration required to close a VAD segment."""
        return self.get("vad_silence_duration_ms", 400)

    @property
    def show_recording_overlay(self) -> bool:
        """Get the on-screen recording overlay setting."""
        return self.get("show_recording_overlay", True)

    @property
    def start_with_windows(self) -> bool:
        """Get the start with windows setting."""
        return self.get("start_with_windows", True)

    @property
    def pause_media_while_recording(self) -> bool:
        """Get the pause media while recording setting."""
        return self.get("pause_media_while_recording", True)

    @property
    def keep_microphone_ready(self) -> bool:
        """Get whether microphone access stays open between recordings."""
        return self.get("keep_microphone_ready", False)

    @property
    def enable_logging(self) -> bool:
        """Get the training-data logging setting."""
        return self.get("enable_logging", False) is True

    @property
    def diagnostic_logging(self) -> bool:
        return self.get("diagnostic_logging", False) is True

    @property
    def diagnostic_debug(self) -> bool:
        return self.get("diagnostic_debug", False) is True

    @property
    def enable_statistics(self) -> bool:
        """Collection eligibility for newly started dictation sessions."""
        return self.get("enable_statistics", True) is True

    @property
    def ollama_enabled(self) -> bool:
        """Whether the Ollama LLM post-processor is enabled."""
        return self.get("ollama_enabled", True)

    @property
    def ollama_endpoint(self) -> str:
        """URL of the Ollama endpoint to use for LLM requests."""
        return self.get("ollama_endpoint", "http://localhost:11434")

    @property
    def ollama_model_name(self) -> str:
        """Default Ollama model name to use for post-processing."""
        return self.get("ollama_model_name", DEFAULT_OLLAMA_MODEL_NAME)

    @property
    def ollama_timeout_seconds(self) -> int:
        """Timeout in seconds for Ollama requests; values below the minimum are raised."""
        raw_timeout = self.get("ollama_timeout_seconds", DEFAULT_OLLAMA_TIMEOUT_SECONDS)
        try:
            timeout_seconds = float(raw_timeout)
        except (TypeError, ValueError):
            return DEFAULT_OLLAMA_TIMEOUT_SECONDS

        if timeout_seconds <= 0:
            return DEFAULT_OLLAMA_TIMEOUT_SECONDS

        return int(max(timeout_seconds, MIN_OLLAMA_TIMEOUT_SECONDS))

    @property
    def ollama_preload_model(self) -> bool:
        """Whether to attempt to preload/warm the Ollama model on startup."""
        return self.get("ollama_preload_model", True)

    @property
    def speaker_names(self) -> tuple[str, ...]:
        """Names of the person dictating, used to drop invented greetings to them."""
        return tuple(self.get("speaker_names", DEFAULT_CONFIG["speaker_names"]))


def get_config() -> Config:
    """Get the global config instance."""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance
