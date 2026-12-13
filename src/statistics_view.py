"""Statistics tab: turn usage summaries into display values, then draw them.

``build_statistics_view`` does the math and wording; ``render_statistics`` only
lays out cards from that view. Nothing here reads transcript content.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import customtkinter as ctk

from .usage_stats import EXPORT_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from .usage_stats import Latency, ModelGroup, StageSummary, StatisticsSummary

MUTED_TEXT = ("gray35", "gray70")


def write_statistics_csv(
    path: str | Path, rows: Iterable[Mapping[str, object]]
) -> None:
    """Write the service's flattened, content-free export outside its transaction."""
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EXPORT_COLUMNS)
        writer.writeheader()
        for row in rows:
            values = {key: row.get(key) for key in EXPORT_COLUMNS}
            for key, value in values.items():
                if isinstance(value, str) and (
                    value.startswith(("\t", "\r", "\n"))
                    or value.lstrip().startswith(("=", "+", "-", "@"))
                ):
                    values[key] = "'" + value
            writer.writerow(values)


Row = tuple[str, str]


@dataclass(frozen=True)
class Headline:
    """One large number with its unit and a one-line caption."""

    value: str
    unit: str
    caption: str


# Placeholder for the empty-history view, which draws no headlines.
_NO_HEADLINE = Headline("", "", "")


@dataclass(frozen=True)
class WaitRange:
    """Median and p95 wait placed on a 0..scale track."""

    median_fraction: float
    p95_fraction: float
    p95: str
    scale: str


@dataclass(frozen=True)
class Segment:
    """One outcome's slice of the session bar; kind selects its color."""

    kind: str
    label: str
    count: int
    start: float
    share: float


@dataclass(frozen=True)
class Bar:
    """A labelled bar; fraction is its length relative to the longest bar."""

    label: str
    detail: str
    value: str
    fraction: float
    muted: bool = False


@dataclass(frozen=True)
class StatisticsView:
    """Display-ready statistics; the Statistics tab renders this without math."""

    notices: tuple[str, ...]
    empty: tuple[str, str] | None
    words: Headline = _NO_HEADLINE
    wait: Headline = _NO_HEADLINE
    wait_range: WaitRange | None = None
    tiles: tuple[Row, ...] = ()
    outcomes: tuple[Segment, ...] = ()
    stages: tuple[Bar, ...] = ()
    models: tuple[Bar, ...] = ()
    issues_title: str = ""
    issues: tuple[Row, ...] = ()
    issues_note: str = ""
    footnotes: tuple[str, ...] = ()


_STAGE_LABELS = {
    "capture": "Recording",
    "preparation": "Preparation",
    "live_whisper": "Live Whisper",
    "offline_segmentation": "Offline segmentation",
    "offline_whisper": "Offline Whisper",
    "local_cleanup": "Text cleanup",
    "ollama_cleanup": "Ollama cleanup",
    "clipboard": "Clipboard",
}
# Bar order of "How sessions ended": delivered first, problems last.
_OUTCOMES = (
    ("success", "Delivered"),
    ("running", "In progress"),
    ("cancelled", "Cancelled"),
    ("no_speech", "No speech"),
    ("failed", "Failed"),
    ("interrupted", "Interrupted"),
)
_ISSUE_LABELS = {
    "unknown_error": "Unexpected error",
    "capture_start_failed": "Microphone didn't start",
    "capture_failed": "Recording failed",
    "live_degraded": "Live transcription fell behind",
    "vad_unavailable": "Speech detection unavailable",
    "vad_error": "Speech detection failed",
    "whisper_failed": "Whisper failed",
    "local_cleanup_failed": "Text cleanup failed",
    "cleanup_unavailable": "Ollama cleanup unavailable",
    "cleanup_timeout": "Ollama cleanup timed out",
    "cleanup_unreachable": "Ollama unreachable",
    "cleanup_unreachable_skip": "Ollama skipped while unreachable",
    "cleanup_request_failed": "Ollama request failed",
    "cleanup_context_skip": "Ollama skipped: text too long",
    "cleanup_output_rejected": "Ollama output rejected",
    "cleanup_empty": "Ollama returned nothing",
    "clipboard_failed": "Clipboard failed",
}
# Codes main.py records only as category="routing": normal paths, not problems.
# The session outcome or normal_routing_counts already reports them.
_ROUTING_CODES = frozenset({"no_audio", "live_empty", "vad_no_segments"})
# Average typing speed used for the "time to type" estimate.
_TYPING_WPM = 40
# Keep the smallest nonzero bar visible next to much longer ones.
_MIN_BAR_FRACTION = 0.005


def _seconds(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value < 0.1:
        # Quick steps read as zero in seconds; milliseconds show they ran.
        return "<1 ms" if 0 < value < 0.0005 else f"{value * 1000:.0f} ms"
    return f"{value:.2f} s" if value < 1 else f"{value:.1f} s"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _minutes(value: float) -> str:
    return f"{value:.0f} min" if value < 120 else f"{value / 60:.1f} h"


def _split_unit(text: str) -> tuple[str, str]:
    """Split "0.82 s" into ("0.82", "s") so the number can be drawn larger."""
    value, _, unit = text.rpartition(" ")
    return (value, unit) if value else (text, "")


def _stage_ran(value: StageSummary) -> bool:
    return bool(value.get("success_count") or value.get("failed_count"))


def _stage_counts(value: StageSummary) -> str:
    counts = [
        f"{value[key]} {word}"
        for key, word in (
            ("success_count", "ok"),
            ("failed_count", "failed"),
            ("off_count", "off"),
            ("skipped_count", "skipped"),
        )
        if value.get(key)
    ]
    return " · ".join(counts) or "no attempts"


def _words_headline(summary: StatisticsSummary) -> Headline:
    words = summary.get("delivered_words") or 0
    caption = []
    if (minutes := summary.get("captured_minutes")) is not None:
        caption.append(f"{_minutes(minutes)} recorded")
    if words:
        caption.append(
            f"about {_minutes(words / _TYPING_WPM)} to type at {_TYPING_WPM} wpm"
        )
    return Headline(
        f"{words:,}",
        "word" if words == 1 else "words",
        " · ".join(caption) or "delivered to the clipboard",
    )


def _wait_range(latency: Latency) -> WaitRange | None:
    median, p95 = latency.get("median_seconds"), latency.get("p95_seconds")
    if median is None or p95 is None:
        return None
    # Leave headroom past p95 so its label never collides with the scale end.
    scale = max(1, math.ceil(p95 * 1.2))
    return WaitRange(median / scale, p95 / scale, f"p95 {_seconds(p95)}", f"{scale} s")


def _outcome_segments(counts: Mapping[str, int]) -> tuple[Segment, ...]:
    shown = [
        (kind, label, counts[kind]) for kind, label in _OUTCOMES if counts.get(kind)
    ]
    total = sum(count for _, _, count in shown)
    segments, start = [], 0
    for kind, label, count in shown:
        segments.append(Segment(kind, label, count, start / total, count / total))
        start += count
    return tuple(segments)


def _bars(
    items: Sequence[tuple[str, str, float | None, bool]], longest_first: bool
) -> tuple[Bar, ...]:
    """Scale (label, detail, seconds, muted) items to the longest; None sorts last."""
    longest = max((item[2] for item in items if item[2] is not None), default=0)
    direction = -1 if longest_first else 1
    ordered = sorted(
        items, key=lambda item: (item[2] is None, direction * (item[2] or 0))
    )
    return tuple(
        Bar(
            label,
            detail,
            _seconds(seconds),
            max(seconds / longest, _MIN_BAR_FRACTION) if seconds and longest else 0,
            muted,
        )
        for label, detail, seconds, muted in ordered
    )


def _stage_bars(stages: Mapping[str, StageSummary]) -> tuple[Bar, ...]:
    # Recording is the user's talking time, shown as a tile instead.
    return _bars(
        [
            (
                _STAGE_LABELS.get(name, name.replace("_", " ").capitalize()),
                _stage_counts(value),
                value.get("mean_seconds"),
                # Live Whisper runs while the user talks, so it rarely adds wait.
                name == "live_whisper",
            )
            for name, value in stages.items()
            if name != "capture"
            and (
                _stage_ran(value)
                or value.get("skipped_count")
                or value.get("off_count")
            )
        ],
        longest_first=True,
    )


def _model_bars(groups: Iterable[ModelGroup]) -> tuple[Bar, ...]:
    items = []
    for group in groups:
        label = (
            f"{group.get('whisper_model') or 'unknown'} · "
            f"{(group.get('whisper_device') or 'unknown').upper()}"
        )
        if group.get("cleanup_enabled"):
            label += f" + {group.get('cleanup_model') or 'unknown'} cleanup"
        sessions = group.get("sessions", 0)
        detail = f"{sessions} session{'s' * (sessions != 1)}"
        items.append(
            (label, detail, group.get("latency", {}).get("median_seconds"), False)
        )
    return _bars(items, longest_first=False)


def _issue_rows(summary: StatisticsSummary) -> tuple[str, tuple[Row, ...], str]:
    issues = sorted(
        (
            (code, count)
            for code, count in summary.get("issues", {}).items()
            if count and code not in _ROUTING_CODES
        ),
        key=lambda item: (-item[1], item[0]),
    )
    rows = tuple(
        (_ISSUE_LABELS.get(code, code.replace("_", " ").capitalize()), str(count))
        for code, count in issues
    )
    recovered = summary.get("recovered_failures", 0)
    title = f"Hiccups · {recovered} fixed automatically" if recovered else "Hiccups"
    notes = []
    denominator = summary.get("fallback_denominator", 0)
    if denominator:
        notes.append(
            f"{summary.get('fallback_count', 0)} of {denominator} transcriptions "
            "needed the fallback path."
        )
    routing = summary.get("normal_routing_counts", {})
    routed = [
        f"{routing[code]} {text}"
        for code, text in (
            ("live_empty", "with empty live text"),
            ("vad_no_segments", "with no speech segments"),
        )
        if routing.get(code)
    ]
    if routed:
        notes.append(f"Routed offline as normal: {', '.join(routed)}.")
    return title, rows, "\n".join(notes)


def build_statistics_view(summary: StatisticsSummary) -> StatisticsView:
    """Turn service aggregates into display values, sizes, and labels."""
    notices = []
    if not summary.get("storage_available", True):
        notices.append("Storage unavailable. History may be incomplete; try Refresh.")
    if summary.get("incomplete") or summary.get("reconciliation_incomplete"):
        notices.append("Some sessions or measurements may be missing.")
    if not summary.get("sessions", 0):
        empty = (
            ("No sessions yet", "Dictate something, then press Refresh.")
            if summary.get("enabled", True)
            else ("Collection is off", "Turn it on and press Save to start.")
        )
        return StatisticsView(tuple(notices), empty)
    if not summary.get("enabled", True):
        notices.append("Collection is off. Existing history is still shown.")

    latency = summary.get("latency", {})
    issues_title, issues, issues_note = _issue_rows(summary)
    stages = _stage_bars(summary.get("stages", {}))
    footnotes = ["Stage times overlap, so they don't add up to the wait."]
    if any(bar.muted for bar in stages):
        footnotes[0] = "Live Whisper (lighter bar) runs while you talk. " + footnotes[0]
    if latency.get("small_sample"):
        footnotes.insert(
            0,
            f"Fewer than 20 successful sessions so far ({latency.get('count', 0)}), "
            "so speed numbers may swing.",
        )
    return StatisticsView(
        tuple(notices),
        None,
        words=_words_headline(summary),
        wait=Headline(
            *_split_unit(_seconds(latency.get("median_seconds"))),
            "typical wait, stop to clipboard",
        ),
        wait_range=_wait_range(latency),
        tiles=(
            (_percent(summary.get("success_rate")), "success rate"),
            (str(summary.get("sessions", 0)), "sessions"),
            (_seconds(summary.get("mean_capture_seconds")), "average recording"),
        ),
        outcomes=_outcome_segments(summary.get("counts", {})),
        stages=stages,
        models=_model_bars(summary.get("model_groups", [])),
        issues_title=issues_title,
        issues=issues,
        issues_note=issues_note,
        footnotes=tuple(footnotes),
    )


# Statistics charts: (light, dark) pairs, drawn with placed frames so they
# follow CustomTkinter's DPI scaling and appearance mode.
_STAT_CARD = ("gray80", "gray22")
_STAT_TRACK = ("gray68", "gray30")
_STAT_BAR = ("#2F6FC4", "#4A8FE7")
_STAT_BAR_MUTED = ("#9DBDE8", "#2E4D78")
_OUTCOME_COLORS = {
    "success": ("#2E9E5B", "#2FBF71"),
    "running": _STAT_BAR,
    "cancelled": ("gray55", "gray45"),
    "no_speech": ("gray70", "gray33"),
    "failed": ("#C0392B", "#E5534B"),
    "interrupted": ("#C77700", "#F0A500"),
}


def _stat_card(parent: ctk.CTkFrame, title: str = "") -> ctk.CTkFrame:
    card = ctk.CTkFrame(parent, fg_color=_STAT_CARD, corner_radius=8)
    card.grid_columnconfigure(0, weight=1)
    if title:
        ctk.CTkLabel(
            card,
            text=title.upper(),
            anchor="w",
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 0))
    return card


def _headline_card(parent: ctk.CTkFrame, headline: Headline) -> ctk.CTkFrame:
    card = _stat_card(parent)
    number = ctk.CTkFrame(card, fg_color="transparent")
    number.grid(row=0, column=0, sticky="w", padx=14, pady=(10, 0))
    ctk.CTkLabel(
        number, text=headline.value, font=ctk.CTkFont(size=40, weight="bold")
    ).grid(row=0, column=0, sticky="s")
    ctk.CTkLabel(
        number,
        text=headline.unit,
        text_color=MUTED_TEXT,
        font=ctk.CTkFont(size=18, weight="bold"),
    ).grid(row=0, column=1, sticky="s", padx=(6, 0), pady=(0, 7))
    ctk.CTkLabel(
        card,
        text=headline.caption,
        anchor="w",
        justify="left",
        text_color=MUTED_TEXT,
        wraplength=300,
    ).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 12))
    return card


def _tile_card(parent: ctk.CTkFrame, value: str, label: str) -> ctk.CTkFrame:
    card = _stat_card(parent)
    ctk.CTkLabel(
        card, text=value, anchor="w", font=ctk.CTkFont(size=24, weight="bold")
    ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 0))
    ctk.CTkLabel(card, text=label, anchor="w", text_color=MUTED_TEXT).grid(
        row=1, column=0, sticky="w", padx=14, pady=(0, 10)
    )
    return card


def _wait_card(
    parent: ctk.CTkFrame, headline: Headline, wait: WaitRange | None
) -> ctk.CTkFrame:
    """Wait headline with the median dot and p95 marker on a track below it."""
    card = _headline_card(parent, headline)
    if wait is None:
        return card
    strip = ctk.CTkFrame(card, fg_color="transparent", height=18)
    strip.grid(row=2, column=0, sticky="ew", padx=14)
    ctk.CTkFrame(strip, fg_color=_STAT_TRACK, height=4, corner_radius=2).place(
        relx=0, rely=0.5, relwidth=1, anchor="w"
    )
    ctk.CTkFrame(strip, fg_color=_STAT_BAR_MUTED, height=8, corner_radius=4).place(
        relx=wait.median_fraction,
        rely=0.5,
        relwidth=wait.p95_fraction - wait.median_fraction,
        anchor="w",
    )
    for fraction, size in ((wait.p95_fraction, 10), (wait.median_fraction, 16)):
        ctk.CTkFrame(
            strip, fg_color=_STAT_BAR, width=size, height=size, corner_radius=size // 2
        ).place(relx=fraction, rely=0.5, anchor="center")
    ticks = ctk.CTkFrame(card, fg_color="transparent", height=18)
    ticks.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 10))
    for text, fraction, anchor in (
        ("0 s", 0, "nw"),
        # Grow the p95 label away from the nearer end label so they never overlap.
        (wait.p95, wait.p95_fraction, "nw" if wait.p95_fraction < 0.5 else "ne"),
        (wait.scale, 1, "ne"),
    ):
        ctk.CTkLabel(
            ticks,
            text=text,
            height=16,
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=11),
        ).place(relx=fraction, rely=0, anchor=anchor)
    return card


def _outcome_card(parent: ctk.CTkFrame, segments: tuple[Segment, ...]) -> ctk.CTkFrame:
    card = _stat_card(parent, "How sessions ended")
    strip = ctk.CTkFrame(card, fg_color="transparent", height=22)
    strip.grid(row=1, column=0, sticky="ew", padx=14, pady=(8, 6))
    for segment in segments:
        # A card-colored border leaves a thin gap between neighbouring slices.
        ctk.CTkFrame(
            strip,
            fg_color=_OUTCOME_COLORS[segment.kind],
            corner_radius=0,
            border_width=1,
            border_color=_STAT_CARD,
        ).place(relx=segment.start, rely=0, relwidth=segment.share, relheight=1)
    legend = ctk.CTkFrame(card, fg_color="transparent")
    legend.grid(row=2, column=0, sticky="w", padx=14, pady=(0, 10))
    for index, segment in enumerate(segments):
        item = ctk.CTkFrame(legend, fg_color="transparent")
        item.grid(row=index // 5, column=index % 5, sticky="w", padx=(0, 14))
        ctk.CTkFrame(
            item,
            width=10,
            height=10,
            corner_radius=2,
            fg_color=_OUTCOME_COLORS[segment.kind],
        ).grid(row=0, column=0, padx=(0, 6))
        ctk.CTkLabel(item, text=segment.label, height=20, text_color=MUTED_TEXT).grid(
            row=0, column=1
        )
        ctk.CTkLabel(
            item, text=str(segment.count), height=20, font=ctk.CTkFont(weight="bold")
        ).grid(row=0, column=2, padx=(4, 0))
    return card


def _bar_card(
    parent: ctk.CTkFrame, title: str, bars: tuple[Bar, ...], label_width: int
) -> ctk.CTkFrame:
    card = _stat_card(parent, title)
    rows = ctk.CTkFrame(card, fg_color="transparent")
    rows.grid(row=1, column=0, sticky="ew", padx=14, pady=(6, 12))
    rows.grid_columnconfigure(1, weight=1)
    for index, bar in enumerate(bars):
        text = ctk.CTkFrame(rows, fg_color="transparent")
        text.grid(row=index, column=0, sticky="w", pady=3)
        ctk.CTkLabel(
            text,
            text=bar.label,
            height=18,
            anchor="w",
            justify="left",
            wraplength=label_width,
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            text,
            text=bar.detail,
            height=14,
            anchor="w",
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=11),
        ).grid(row=1, column=0, sticky="w")
        track = ctk.CTkFrame(rows, fg_color="transparent", height=14)
        track.grid(row=index, column=1, sticky="ew", padx=10)
        if bar.fraction:
            ctk.CTkFrame(
                track,
                fg_color=_STAT_BAR_MUTED if bar.muted else _STAT_BAR,
                corner_radius=3,
            ).place(relx=0, rely=0, relwidth=bar.fraction, relheight=1)
        ctk.CTkLabel(
            rows, text=bar.value, anchor="e", font=ctk.CTkFont(weight="bold")
        ).grid(row=index, column=2, sticky="e")
    return card


def _issues_card(parent: ctk.CTkFrame, view: StatisticsView) -> ctk.CTkFrame:
    card = _stat_card(parent, view.issues_title)
    rows = ctk.CTkFrame(card, fg_color="transparent")
    rows.grid(
        row=1, column=0, sticky="ew", padx=14, pady=(6, 4 if view.issues_note else 12)
    )
    rows.grid_columnconfigure(0, weight=1)
    for index, (label, count) in enumerate(view.issues):
        ctk.CTkLabel(rows, text=label, height=24, anchor="w").grid(
            row=index, column=0, sticky="w"
        )
        ctk.CTkLabel(rows, text=count, height=24, font=ctk.CTkFont(weight="bold")).grid(
            row=index, column=1, sticky="e"
        )
    if not view.issues:
        ctk.CTkLabel(rows, text="No problems recorded.", text_color=MUTED_TEXT).grid(
            row=0, column=0, sticky="w"
        )
    if view.issues_note:
        ctk.CTkLabel(
            card,
            text=view.issues_note,
            anchor="w",
            justify="left",
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=11),
            wraplength=280,
        ).grid(row=2, column=0, sticky="w", padx=14, pady=(0, 12))
    return card


def render_statistics(body: ctk.CTkFrame, view: StatisticsView) -> None:
    """Rebuild the Statistics body from a display-ready view."""
    for child in body.winfo_children():
        child.destroy()
    row = 0
    for notice in view.notices:
        ctk.CTkLabel(
            body,
            text=notice,
            anchor="w",
            justify="left",
            fg_color=("#FFF4D6", "#3A2C13"),
            text_color=("#704400", "#FFD27F"),
            corner_radius=6,
            wraplength=600,
        ).grid(row=row, column=0, sticky="ew", pady=(0, 6), ipadx=8, ipady=4)
        row += 1
    if view.empty is not None:
        title, hint = view.empty
        ctk.CTkLabel(body, text=title, font=ctk.CTkFont(size=18, weight="bold")).grid(
            row=row, column=0, pady=(32, 4)
        )
        ctk.CTkLabel(body, text=hint, text_color=MUTED_TEXT).grid(
            row=row + 1, column=0, pady=(0, 32)
        )
        return

    # Each layout row is a list of (card builder, relative column width).
    layout = [
        [
            (partial(_headline_card, headline=view.words), 6),
            (partial(_wait_card, headline=view.wait, wait=view.wait_range), 5),
        ],
        [(partial(_tile_card, value=v, label=lbl), 1) for v, lbl in view.tiles],
    ]
    if view.outcomes:
        layout.append([(partial(_outcome_card, segments=view.outcomes), 1)])
    if view.stages:
        title = "Where processing time goes (average per session)"
        layout.append(
            [
                (
                    partial(_bar_card, title=title, bars=view.stages, label_width=180),
                    1,
                )
            ]
        )
    layout.append(
        [
            (
                partial(
                    _bar_card,
                    title="Wait by setup (median)",
                    bars=view.models,
                    label_width=150,
                ),
                1,
            ),
            (partial(_issues_card, view=view), 1),
        ]
    )
    for cards in layout:
        frame = ctk.CTkFrame(body, fg_color="transparent")
        frame.grid(row=row, column=0, sticky="ew", pady=(12 if row else 8, 0))
        for column, (build, weight) in enumerate(cards):
            frame.grid_columnconfigure(column, weight=weight, uniform="stat")
            build(frame).grid(
                row=0, column=column, sticky="nsew", padx=(12 if column else 0, 0)
            )
        row += 1
    for note in view.footnotes:
        ctk.CTkLabel(
            body,
            text=note,
            anchor="w",
            justify="left",
            text_color=MUTED_TEXT,
            font=ctk.CTkFont(size=12),
            wraplength=600,
        ).grid(row=row, column=0, sticky="w", pady=(8, 0))
        row += 1
