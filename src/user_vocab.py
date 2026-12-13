"""Load user-specific vocabulary lines for the transcript cleanup prompt."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import diagnostics
from .config import get_app_data_dir

DEFAULT_USER_VOCAB_PATH = Path(__file__).resolve().parents[1] / "user_vocab.json"


def _get_default_user_vocab_path() -> Path:
    """Return the vocabulary path for the current launch mode."""
    if getattr(sys, "frozen", False):
        return get_app_data_dir() / "user_vocab.json"
    return DEFAULT_USER_VOCAB_PATH


def load_user_vocab(path: Path | None = None) -> list[str]:
    """Return vocabulary lines for the cleanup prompt, or an empty list.

    The file is a list of ``{"category": str, "text": str}`` entries, each
    rendered as ``"category: text"``. Malformed entries are skipped with a
    warning that names only their position, never their contents.
    """
    vocab_path = Path(path) if path is not None else _get_default_user_vocab_path()
    if not vocab_path.exists():
        return []

    try:
        raw_data = json.loads(vocab_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        diagnostics.warning("Failed to load user vocabulary.", exception=exc)
        return []

    if not isinstance(raw_data, list):
        diagnostics.warning("User vocabulary file must contain a JSON list.")
        return []

    lines: list[str] = []
    for index, entry in enumerate(raw_data):
        category = entry.get("category") if isinstance(entry, dict) else None
        text = entry.get("text") if isinstance(entry, dict) else None
        if not isinstance(category, str) or not isinstance(text, str):
            diagnostics.warning(
                "Skipping user vocabulary entry. Expected string 'category' and 'text'.",
                entry_index=index,
            )
            continue
        lines.append(f"{category}: {text}")
    return lines
