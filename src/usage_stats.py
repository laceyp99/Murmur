"""Content-free local usage statistics. All disk access belongs to one worker.

``summary().result()`` is also a FIFO barrier for previously accepted snapshots.
Unknown measurements remain None. Words are supplied as len(final_text.split()).
Model names are the only caller-supplied free text; never pass transcript content.
"""

from __future__ import annotations

import errno
import json
import math
import queue
import sqlite3
import statistics
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

STAGES = (
    "capture",
    "preparation",
    "live_whisper",
    "offline_segmentation",
    "offline_whisper",
    "local_cleanup",
    "ollama_cleanup",
    "clipboard",
)
# Issues may also name finalization, for failures the handler cannot place.
ISSUE_STAGES = (*STAGES, "finalization")
# "off" means the feature was disabled; "skipped" means enabled but not needed.
StageOutcome = Literal["running", "success", "failed", "skipped", "off", "cancelled"]
SessionOutcome = Literal["success", "failed", "no_speech", "cancelled", "interrupted"]
STAGE_OUTCOMES = {"running", "success", "failed", "skipped", "off", "cancelled"}
TERMINAL_OUTCOMES = {"success", "failed", "no_speech", "cancelled", "interrupted"}
ISSUE_CODES = frozenset(
    {
        "unknown_error",
        "capture_start_failed",
        "capture_failed",
        "no_audio",
        "live_degraded",
        "live_empty",
        "vad_unavailable",
        "vad_error",
        "vad_no_segments",
        "whisper_failed",
        "local_cleanup_failed",
        "cleanup_unavailable",
        "cleanup_timeout",
        "cleanup_unreachable",
        "cleanup_unreachable_skip",
        "cleanup_request_failed",
        "cleanup_context_skip",
        "cleanup_output_rejected",
        "cleanup_empty",
        "clipboard_failed",
    }
)
CATEGORIES = {"error", "unavailable", "routing", "skip"}
SCHEMA_VERSION = 1
# Pause before retrying a final snapshot when another instance holds the lock.
_FINAL_WRITE_RETRY_SECONDS = 0.5


class Latency(TypedDict):
    count: int
    median_seconds: float | None
    p95_seconds: float | None
    small_sample: bool


class StageSummary(TypedDict):
    count: int
    attempts: int
    success_count: int
    failed_count: int
    skipped_count: int
    off_count: int
    seconds_count: int
    mean_seconds: float | None
    failed_seconds_count: int
    mean_failed_seconds: float | None


class CleanupGroup(StageSummary):
    model: str | None


class ModelGroup(TypedDict):
    whisper_model: str | None
    whisper_device: str | None
    cleanup_enabled: bool | None
    cleanup_model: str | None
    sessions: int
    recording_count: int
    mean_capture_seconds: float | None
    inference_work_seconds: float | None
    latency: Latency


class StatisticsSummary(TypedDict):
    range: str
    sessions: int
    counts: dict[str, int]
    active_sessions: int
    success_rate: float | None
    fallback_count: int
    fallback_denominator: int
    fallback_rate: float | None
    normal_routing_counts: dict[str, int]
    captured_minutes: float | None
    recording_count: int
    mean_capture_seconds: float | None
    delivered_words: int | None
    delivered_word_sample_count: int
    latency: Latency
    stages: dict[str, StageSummary]
    model_groups: list[ModelGroup]
    cleanup_groups: list[CleanupGroup]
    issues: dict[str, int]
    recovered_failures: int
    incomplete: bool
    reconciliation_incomplete: bool
    storage_available: bool
    storage_error: str | None
    enabled: bool | None


# Historical SQLite payloads contain nested JSON from several schema versions.
type _StoredRow = dict[str, Any]
type ExportRow = dict[str, str | int | float | None]


def _utc() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class SessionMetadata:
    whisper_model: str | None = None
    whisper_device: str | None = None
    cleanup_enabled: bool | None = None
    cleanup_model: str | None = None
    capture_seconds: float | None = None
    final_word_count: int | None = None
    stop_to_clipboard_seconds: float | None = None
    transcription_route: str | None = None
    reached_transcription: bool | None = None
    error_fallback: bool | None = None


def _metadata(current: SessionMetadata, values: dict) -> SessionMetadata:
    for key, value in values.items():
        if key not in SessionMetadata.__dataclass_fields__:
            raise ValueError(f"Unsupported statistics field: {key}")
        if value is None:
            continue
        if key.endswith("seconds"):
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        elif key == "final_word_count":
            valid = type(value) is int and value >= 0
        elif key in {"cleanup_enabled", "reached_transcription", "error_fallback"}:
            valid = type(value) is bool
        elif key == "transcription_route":
            valid = value in {"live", "offline_segmented", "full_clip"}
        elif key == "whisper_device":
            valid = value in {"cpu", "cuda", "mps"}
        else:
            valid = isinstance(value, str) and len(value) <= 256
        if not valid:
            raise ValueError(f"Invalid statistics field: {key}")
    return replace(current, **values)


@dataclass(frozen=True)
class StageSnapshot:
    name: str
    outcome: StageOutcome
    seconds: float | None = None
    success_seconds: float | None = None
    failed_seconds: float | None = None
    attempts: int = 0
    success_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    failed_timed_attempts: int = 0
    off_count: int = 0


@dataclass(frozen=True)
class IssueSnapshot:
    stage: str
    code: str
    category: str
    recovered: bool
    count: int = 1


@dataclass(frozen=True)
class SessionSnapshot:
    session_id: str
    run_id: str
    generation: int
    started_at: str
    finished_at: str | None
    outcome: str
    metadata: SessionMetadata
    stages: tuple[StageSnapshot, ...]
    issues: tuple[IssueSnapshot, ...]


def _add(left: float | None, right: float | None) -> float | None:
    return left if right is None else (left or 0) + right


class SessionCollector:
    """Accumulate bounded stage/issue totals; terminal ownership is immutable."""

    def __init__(self, service: UsageStatsService, generation: int) -> None:
        self._service = service
        self._lock = threading.Lock()
        self._snapshot = SessionSnapshot(
            str(uuid.uuid4()),
            service.run_id,
            generation,
            _utc(),
            None,
            "running",
            SessionMetadata(),
            (),
            (),
        )

    @property
    def session_id(self) -> str:
        """Identifier shared with the session's training-data row."""
        return self._snapshot.session_id

    def _publish(self) -> None:
        self._service._submit(self._snapshot)

    def update(self, **allowed_metadata: object) -> None:
        with self._lock:
            if self._snapshot.outcome != "running":
                return
            self._snapshot = replace(
                self._snapshot,
                metadata=_metadata(self._snapshot.metadata, allowed_metadata),
            )
            self._publish()

    def stage(self, name: str, outcome: str, seconds: float | None = None) -> None:
        """Count one attempt of a stage; record problems separately with issue()."""
        if name not in STAGES or outcome not in STAGE_OUTCOMES:
            raise ValueError("Invalid statistics stage/outcome")
        outcome = cast("StageOutcome", outcome)
        if seconds is not None and (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError("Invalid stage duration")
        with self._lock:
            if self._snapshot.outcome != "running":
                return
            stages = {stage.name: stage for stage in self._snapshot.stages}
            old = stages.get(name, StageSnapshot(name, outcome))
            stages[name] = StageSnapshot(
                name,
                outcome,
                _add(old.seconds, seconds),
                _add(old.success_seconds, seconds if outcome == "success" else None),
                _add(old.failed_seconds, seconds if outcome == "failed" else None),
                old.attempts + 1,
                old.success_count + (outcome == "success"),
                old.failed_count + (outcome == "failed"),
                old.skipped_count + (outcome == "skipped"),
                old.failed_timed_attempts
                + (outcome == "failed" and seconds is not None),
                off_count=old.off_count + (outcome == "off"),
            )
            self._snapshot = replace(self._snapshot, stages=tuple(stages.values()))
            self._publish()

    def _issue(self, stage: str, code: str, category: str, recovered: bool) -> None:
        if (
            stage not in ISSUE_STAGES
            or category not in CATEGORIES
            or type(recovered) is not bool
        ):
            raise ValueError("Invalid statistics issue")
        code = code if code in ISSUE_CODES else "unknown_error"
        issues = {
            (i.stage, i.code, i.category, i.recovered): i for i in self._snapshot.issues
        }
        key = stage, code, category, recovered
        old = issues.get(key)
        issues[key] = IssueSnapshot(*key, count=old.count + 1 if old else 1)
        self._snapshot = replace(self._snapshot, issues=tuple(issues.values()))

    def issue(
        self, stage: str, code: str, category: str = "error", recovered: bool = False
    ) -> None:
        with self._lock:
            if self._snapshot.outcome != "running":
                return
            self._issue(stage, code, category, recovered)
            self._publish()

    def issue_once(
        self,
        stage: str,
        code: str,
        category: str = "error",
        covered_by: tuple[str, ...] = (),
    ) -> None:
        """Record a terminal issue unless an observer already counted the cause.

        covered_by lists other codes that already explain the same failure.
        """
        with self._lock:
            if self._snapshot.outcome != "running" or any(
                (issue.stage == stage and issue.code == code)
                or issue.code in covered_by
                for issue in self._snapshot.issues
            ):
                return
            self._issue(stage, code, category, False)
            self._publish()

    def finish(self, outcome: SessionOutcome, **allowed_metadata: object) -> None:
        if outcome not in TERMINAL_OUTCOMES:
            raise ValueError("Invalid terminal outcome")
        with self._lock:
            if self._snapshot.outcome != "running":
                return
            issues = {}
            for issue in self._snapshot.issues:
                recovered = issue.recovered or (
                    outcome == "success" and issue.category in {"error", "unavailable"}
                )
                key = issue.stage, issue.code, issue.category, recovered
                previous = issues.get(key)
                issues[key] = replace(
                    issue,
                    recovered=recovered,
                    count=issue.count + (previous.count if previous else 0),
                )
            self._snapshot = replace(
                self._snapshot,
                outcome=outcome,
                finished_at=_utc(),
                metadata=_metadata(self._snapshot.metadata, allowed_metadata),
                issues=tuple(issues.values()),
            )
            self._publish()


class _RunLock:
    """Hold a one-byte OS file lock; probe errors never establish owner death."""

    def __init__(self, path: Path) -> None:
        self.handle = path.open("a+b")
        try:
            self.handle.seek(0, 2)
            if not self.handle.tell():
                self.handle.write(b"\0")
                self.handle.flush()
            self.handle.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.handle.close()
            raise

    def close(self) -> None:
        self.handle.close()


def _owner_dead(path: Path) -> bool | None:
    # A missing file is uncertain, since it may be inaccessible or moved.
    if not path.is_file():
        return None
    try:
        probe = _RunLock(path)
    except OSError as exc:
        return (
            False if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK} else None
        )
    except ImportError:
        return None
    probe.close()
    return True


class StatisticsBusyError(RuntimeError):
    """The bounded control admission path is busy or closed."""


class UsageStatsService:
    """One worker/connection, with bounded nonblocking admission.

    Production callers use get_usage_stats(); explicit instances support isolated
    tests and independent-instance deletion/reconciliation tests.
    StatisticsSummary uses fractional rates and None for empty numeric samples
    and zero denominators.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        enabled: bool | None = None,
        provenance: dict[str, str | bool | None] | None = None,
    ) -> None:
        from .config import get_statistics_db_path

        if enabled is not None and type(enabled) is not bool:
            raise ValueError("enabled must be bool or None")
        self.path = Path(path) if path is not None else get_statistics_db_path()
        self.run_id = str(uuid.uuid4())
        self._enabled = enabled
        self._provenance = dict(provenance) if provenance is not None else None
        self._generation: int | None = None
        self._incomplete = False
        self._reconciliation_incomplete = False
        self._storage_error: str | None = None
        self._run_lock: _RunLock | None = None
        self._lock_dir = self.path.parent / (self.path.name + ".runs")
        self._closed = False
        self._state_lock = threading.Lock()
        self._queue = queue.Queue()
        self._snapshot_slots = threading.BoundedSemaphore(128)
        self._control_slots = threading.BoundedSemaphore(8)
        self._pending = set()
        self._latest: dict[str, SessionSnapshot] = {}
        self._admission_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._work, name="usage-statistics", daemon=True
        )
        self._thread.start()

    def set_enabled(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError("enabled must be bool")
        with self._state_lock:
            self._enabled = enabled
            needs_open = enabled and self._generation is None
        if needs_open:
            # Open storage before the next session; busy or closed is harmless.
            self._request("retry")

    def start_session(self) -> SessionCollector | None:
        with self._state_lock:
            if self._closed or self._enabled is False:
                return None
            generation = self._generation
            if generation is None:
                self._incomplete = True
                # Bounded recovery request, with no disk access on this caller.
                self._request("retry")
                return None
        collector = SessionCollector(self, generation)
        collector._publish()
        return collector

    def _submit(self, snapshot: SessionSnapshot) -> None:
        """Queue at most one write per session; it always carries the newest state."""
        with self._state_lock:
            if self._closed:
                self._incomplete = True
                return
            if snapshot.session_id in self._latest:
                self._latest[snapshot.session_id] = snapshot
                return
            if not self._snapshot_slots.acquire(blocking=False):
                self._incomplete = True
                return
            self._latest[snapshot.session_id] = snapshot
            self._queue.put(("snapshot", snapshot.session_id, None))

    def _request(
        self, kind: Literal["retry", "summary", "export", "clear"]
    ) -> Future[Any]:
        # The queue carries different results. Public methods specify each result type.
        future = Future()
        # Admission is called under the state lock only from start_session.
        with self._admission_lock:
            if (
                self._closed
                or kind in self._pending
                or not self._control_slots.acquire(False)
            ):
                future.set_exception(
                    StatisticsBusyError("Statistics request busy or closed")
                )
                return future
            self._pending.add(kind)
            self._queue.put((kind, None, future))
        return future

    def summary(self) -> Future[StatisticsSummary]:
        """Read aggregates after prior submissions; storage failure fails the Future."""
        return self._request("summary")

    def export_rows(self) -> Future[list[ExportRow]]:
        """CSV-ready dictionaries in EXPORT_COLUMNS order, with sorted JSON issues.

        Unknown values remain None. Values are raw; the CSV writer escapes
        spreadsheet formulas. Stage columns start with stage_ to avoid collisions.
        """
        return self._request("export")

    def clear(self) -> Future[None]:
        return self._request("clear")

    def close(self, timeout: float = 1.0) -> bool:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("close requires a finite nonnegative timeout")
        with self._state_lock:
            if not self._closed:
                with self._admission_lock:
                    self._closed = True
                    self._queue.put(("close", None, None))
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(min(timeout, threading.TIMEOUT_MAX))
        return not self._thread.is_alive()

    def _open(self) -> sqlite3.Connection:
        """Open storage and reconcile crashed runs; this run registers on first write."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_dir = self._lock_dir
        lock_dir.mkdir(exist_ok=True)
        connection = None
        try:
            connection = sqlite3.connect(self.path, timeout=0.1)
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA_VERSION):
                raise RuntimeError("unsupported_schema")
            with connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL, incomplete INTEGER NOT NULL)"
                )
                connection.execute("INSERT OR IGNORE INTO metadata VALUES (1,0,0)")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, app_version TEXT, git_commit TEXT, git_dirty INTEGER)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, outcome TEXT NOT NULL, payload TEXT NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS stages (session_id TEXT, name TEXT, payload TEXT NOT NULL, PRIMARY KEY(session_id,name))"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS issues (session_id TEXT, stage TEXT, code TEXT, category TEXT, recovered INTEGER, count INTEGER, PRIMARY KEY(session_id,stage,code,category,recovered))"
                )
                connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                generation = connection.execute(
                    "SELECT generation FROM metadata"
                ).fetchone()[0]
                for (run_id,) in connection.execute(
                    "SELECT DISTINCT run_id FROM sessions WHERE outcome='running'"
                ).fetchall():
                    if run_id == self.run_id:
                        continue
                    dead = _owner_dead(lock_dir / (run_id + ".lock"))
                    if dead is None:
                        self._reconciliation_incomplete = True
                    if dead:
                        for session_id, payload in connection.execute(
                            "SELECT session_id,payload FROM sessions WHERE run_id=? AND outcome='running'",
                            (run_id,),
                        ).fetchall():
                            data = json.loads(payload)
                            data["outcome"] = "interrupted"
                            # Crash time is unknown; never fabricate a finish time.
                            connection.execute(
                                "UPDATE sessions SET outcome='interrupted',payload=? WHERE session_id=?",
                                (json.dumps(data), session_id),
                            )
            self._prune_locks(connection, lock_dir)
            self._generation = generation
            self._storage_error = None
            return connection
        except BaseException:
            if connection is not None:
                connection.close()
            raise

    def _register_run(self, connection: sqlite3.Connection) -> None:
        """Lock and record this run before its first session row is committed."""
        if self._run_lock is None:
            self._run_lock = _RunLock(self._lock_dir / (self.run_id + ".lock"))
        info = self._provenance or {}
        dirty = info.get("git_dirty")
        connection.execute(
            "INSERT OR IGNORE INTO runs VALUES (?,?,?,?)",
            (
                self.run_id,
                info.get("app_version"),
                info.get("git_commit"),
                dirty if type(dirty) is bool else None,
            ),
        )

    def _prune_locks(self, connection: sqlite3.Connection, lock_dir: Path) -> None:
        """Delete exited runs' lock files once no unfinished session needs them."""
        # Leftover lock files are harmless; a later launch retries.
        with suppress(Exception):
            running = {
                run_id
                for (run_id,) in connection.execute(
                    "SELECT DISTINCT run_id FROM sessions WHERE outcome='running'"
                )
            }
            for path in lock_dir.glob("*.lock"):
                if path.stem == self.run_id or path.stem in running:
                    continue
                if _owner_dead(path) is True:
                    # Another instance may be probing the same file right now.
                    with suppress(OSError):
                        path.unlink()

    def _release_lock(self, connection: sqlite3.Connection) -> None:
        """Close this run's lock, deleting it unless a session still needs it."""
        run_lock = self._run_lock
        assert run_lock is not None
        try:
            unfinished = connection.execute(
                "SELECT 1 FROM sessions WHERE run_id=? AND outcome='running'",
                (self.run_id,),
            ).fetchone()
        except Exception:
            unfinished = True
        path = Path(run_lock.handle.name)
        run_lock.close()
        if not unfinished:
            with suppress(OSError):
                path.unlink()

    def _work(self) -> None:
        connection = None
        try:
            self._ensure_enabled()
            # Opted-out runs create no database; runs register on first session.
            if self._enabled:
                try:
                    connection = self._open()
                except Exception:
                    self._storage_error = "storage_unavailable"
                    self._incomplete = True
            while True:
                kind, session_id, future = self._queue.get()
                if kind == "close":
                    break
                connection = self._serve(connection, kind, session_id, future)
        finally:
            if self._run_lock is not None and connection is not None:
                self._release_lock(connection)
            if connection is not None:
                connection.close()

    def _ensure_enabled(self) -> None:
        """Read the statistics opt-in on the worker so startup never waits on it."""
        if self._enabled is not None:
            return
        from .config import get_config

        try:
            enabled = get_config().enable_statistics
        except Exception:
            enabled = False
        with self._state_lock:
            if self._enabled is None:
                self._enabled = enabled

    def _serve(
        self,
        connection: sqlite3.Connection | None,
        kind: str,
        session_id: str | None,
        future: Future[Any] | None,
    ) -> sqlite3.Connection | None:
        """Answer one queued request and return the connection, opened if needed.

        The slot is released even when storage fails, so a broken database
        cannot stall later requests.
        """
        snapshot = None
        if kind == "snapshot":
            with self._state_lock:
                assert session_id is not None
                snapshot = self._latest.pop(session_id)
        result = failure = None
        if future is not None:
            future.set_running_or_notify_cancel()
        try:
            # Opted out with no history: answer empty without creating it.
            rows, gap = [], 0
            if connection is None and (self._enabled or self.path.exists()):
                connection = self._open()
            if connection is not None:
                rows, gap = self._apply(connection, kind, snapshot)
            self._storage_error = None
            if kind == "summary":
                result = self._summary(rows, gap)
            elif kind == "export":
                result = [_export_row(row) for row in rows]
        except Exception:
            self._incomplete = True
            self._storage_error = "storage_unavailable"
            failure = RuntimeError("Statistics storage unavailable")
        finally:
            self._release_slot(kind)
        if future is not None and not future.cancelled():
            if failure is not None:
                future.set_exception(failure)
            else:
                future.set_result(result)
        return connection

    def _apply(
        self,
        connection: sqlite3.Connection,
        kind: str,
        snapshot: SessionSnapshot | None,
    ) -> tuple[list[_StoredRow], int]:
        """Run one request against the database and return any rows it read."""
        if kind == "snapshot":
            assert snapshot is not None
            self._write_final_with_retry(connection, snapshot)
        elif kind == "clear":
            self._clear(connection)
        elif kind in {"summary", "export"}:
            return self._read_rows(connection)
        return [], 0

    def _clear(self, connection: sqlite3.Connection) -> None:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE metadata SET generation=generation+1,incomplete=0"
            )
            for table in ("issues", "stages", "sessions"):
                connection.execute(f"DELETE FROM {table}")
            generation = connection.execute(
                "SELECT generation FROM metadata"
            ).fetchone()[0]
        self._generation = generation
        self._incomplete = False

    def _read_rows(
        self, connection: sqlite3.Connection
    ) -> tuple[list[_StoredRow], int]:
        """Read every session row and the gap flag in one consistent snapshot."""
        with connection:
            connection.execute("BEGIN")
            rows = self._rows(connection)
            gap = connection.execute("SELECT incomplete FROM metadata").fetchone()[0]
        return rows, gap

    def _release_slot(self, kind: str) -> None:
        if kind == "snapshot":
            self._snapshot_slots.release()
        else:
            with self._admission_lock:
                self._pending.discard(kind)
                self._control_slots.release()

    def _write_final_with_retry(
        self, connection: sqlite3.Connection, snapshot: SessionSnapshot
    ) -> None:
        """Retry a final snapshot once if the shared database is briefly locked.

        A lost final write would leave the session running, and a later launch
        would count a delivered dictation as interrupted.
        """
        try:
            self._write(connection, snapshot)
        except sqlite3.OperationalError as error:
            error_code = getattr(error, "sqlite_errorcode", 0) & 0xFF
            if snapshot.outcome == "running" or error_code not in {
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            }:
                raise
            time.sleep(_FINAL_WRITE_RETRY_SECONDS)
            self._write(connection, snapshot)

    def _write(self, connection: sqlite3.Connection, snapshot: SessionSnapshot) -> None:
        if self._provenance is None:
            # Git probes can take seconds; resolve before taking the write lock.
            try:
                from .build_info import get_build_info

                self._provenance = get_build_info()
            except Exception:
                self._provenance = {}
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            generation = connection.execute(
                "SELECT generation FROM metadata"
            ).fetchone()[0]
            if generation != snapshot.generation:
                if self._generation != generation:
                    # Another instance deleted history; this session is lost.
                    self._incomplete = True
                self._generation = generation
                return
            old = connection.execute(
                "SELECT outcome FROM sessions WHERE session_id=?",
                (snapshot.session_id,),
            ).fetchone()
            if old and old[0] != "running":
                return
            self._register_run(connection)
            payload = asdict(snapshot)
            payload.pop("stages")
            payload.pop("issues")
            connection.execute(
                "INSERT OR REPLACE INTO sessions VALUES (?,?,?,?)",
                (
                    snapshot.session_id,
                    snapshot.run_id,
                    snapshot.outcome,
                    json.dumps(payload),
                ),
            )
            for stage in snapshot.stages:
                connection.execute(
                    "INSERT OR REPLACE INTO stages VALUES (?,?,?)",
                    (snapshot.session_id, stage.name, json.dumps(asdict(stage))),
                )
            connection.execute(
                "DELETE FROM issues WHERE session_id=?", (snapshot.session_id,)
            )
            for issue in snapshot.issues:
                connection.execute(
                    "INSERT OR REPLACE INTO issues VALUES (?,?,?,?,?,?)",
                    (
                        snapshot.session_id,
                        issue.stage,
                        issue.code,
                        issue.category,
                        issue.recovered,
                        issue.count,
                    ),
                )
            if self._incomplete:
                connection.execute("UPDATE metadata SET incomplete=1")

    def _rows(self, connection: sqlite3.Connection) -> list[_StoredRow]:
        rows = []
        for session_id, payload, version, commit, dirty in connection.execute(
            "SELECT s.session_id,s.payload,r.app_version,r.git_commit,r.git_dirty FROM sessions s JOIN runs r ON s.run_id=r.run_id ORDER BY s.session_id"
        ):
            data = json.loads(payload)
            metadata = data.pop("metadata")
            data.pop("generation")
            data.update(metadata)
            data.update(
                app_version=version,
                git_commit=commit,
                git_dirty=None if dirty is None else bool(dirty),
            )
            data["stages"] = {
                name: json.loads(value)
                for name, value in connection.execute(
                    "SELECT name,payload FROM stages WHERE session_id=? ORDER BY name",
                    (session_id,),
                )
            }
            data["issues"] = [
                {"stage": s, "code": c, "category": k, "recovered": bool(r), "count": n}
                for s, c, k, r, n in connection.execute(
                    "SELECT stage,code,category,recovered,count FROM issues WHERE session_id=? ORDER BY stage,code,category,recovered",
                    (session_id,),
                )
            ]
            rows.append(data)
        # Chronological, so exports read in order; session IDs are random UUIDs.
        rows.sort(key=lambda row: (row["started_at"], row["session_id"]))
        return rows

    def _summary(self, rows: list[_StoredRow], gap: int) -> StatisticsSummary:
        counts = dict.fromkeys(("running", *sorted(TERMINAL_OUTCOMES)), 0)
        for row in rows:
            counts[row["outcome"]] += 1
        captures = [
            r["capture_seconds"] for r in rows if r["capture_seconds"] is not None
        ]
        words = [
            r["final_word_count"]
            for r in rows
            if r["outcome"] == "success" and r["final_word_count"] is not None
        ]
        eligible = [
            r
            for r in rows
            if r["outcome"] in {"success", "failed", "no_speech"}
            and r["reached_transcription"] is True
        ]
        fallback_count = sum(r["error_fallback"] is True for r in eligible)
        issues = Counter()
        for row in rows:
            for issue in row["issues"]:
                issues[issue["code"]] += issue["count"]
        groups = {}
        cleanups = {}
        for row in rows:
            key = (
                row["whisper_model"],
                row["whisper_device"],
                row["cleanup_enabled"],
                row["cleanup_model"],
            )
            groups.setdefault(key, []).append(row)
            cleanups.setdefault(row["cleanup_model"], []).append(row)
        return {
            "range": "all retained history",
            "sessions": len(rows),
            "counts": counts,
            "active_sessions": counts["running"],
            "success_rate": _ratio(
                counts["success"], counts["success"] + counts["failed"]
            ),
            "fallback_count": fallback_count,
            "fallback_denominator": len(eligible),
            "fallback_rate": _ratio(fallback_count, len(eligible)),
            "normal_routing_counts": {
                code: sum(any(i["code"] == code for i in r["issues"]) for r in rows)
                for code in ("live_empty", "vad_no_segments")
            },
            "captured_minutes": sum(captures) / 60 if captures else None,
            "recording_count": len(captures),
            "mean_capture_seconds": _mean(captures),
            "delivered_words": sum(words) if words else None,
            "delivered_word_sample_count": len(words),
            "latency": _latency(rows),
            "stages": _stage_summary(rows),
            "model_groups": [
                ModelGroup(
                    whisper_model=model,
                    whisper_device=device,
                    cleanup_enabled=enabled,
                    cleanup_model=cleanup,
                    sessions=len(group),
                    recording_count=sum(
                        r["capture_seconds"] is not None for r in group
                    ),
                    mean_capture_seconds=_mean(
                        [
                            r["capture_seconds"]
                            for r in group
                            if r["capture_seconds"] is not None
                        ]
                    ),
                    inference_work_seconds=_mean(
                        [
                            sum(
                                s["seconds"]
                                for name, s in r["stages"].items()
                                if name in {"live_whisper", "offline_whisper"}
                                and s["seconds"] is not None
                            )
                            for r in group
                            if any(
                                s["seconds"] is not None
                                for name, s in r["stages"].items()
                                if name in {"live_whisper", "offline_whisper"}
                            )
                        ]
                    ),
                    latency=_latency(group),
                )
                for (model, device, enabled, cleanup), group in groups.items()
            ],
            "cleanup_groups": [
                CleanupGroup(model=model, **_stage_summary(group)["ollama_cleanup"])
                for model, group in cleanups.items()
            ],
            "issues": dict(sorted(issues.items())),
            "recovered_failures": sum(
                i["count"]
                for r in rows
                for i in r["issues"]
                if i["recovered"] and i["category"] in {"error", "unavailable"}
            ),
            "incomplete": bool(gap or self._incomplete),
            "reconciliation_incomplete": self._reconciliation_incomplete,
            "storage_available": self._storage_error is None,
            "storage_error": self._storage_error,
            "enabled": self._enabled,
        }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _latency(rows: list[_StoredRow]) -> Latency:
    values = sorted(
        r["stop_to_clipboard_seconds"]
        for r in rows
        if r["outcome"] == "success" and r["stop_to_clipboard_seconds"] is not None
    )
    return {
        "count": len(values),
        "median_seconds": statistics.median(values) if values else None,
        "p95_seconds": values[math.ceil(0.95 * len(values)) - 1] if values else None,
        "small_sample": len(values) < 20,
    }


def _stage_summary(rows: list[_StoredRow]) -> dict[str, StageSummary]:
    result: dict[str, StageSummary] = {}
    for name in STAGES:
        stages = [r["stages"][name] for r in rows if name in r["stages"]]
        success = [
            s["success_seconds"] for s in stages if s["success_seconds"] is not None
        ]
        failed = [
            s["failed_seconds"] for s in stages if s["failed_seconds"] is not None
        ]
        failed_attempts = sum(s["failed_timed_attempts"] for s in stages)
        result[name] = {
            "count": len(stages),
            "attempts": sum(s["attempts"] for s in stages),
            "success_count": sum(s["success_count"] for s in stages),
            "failed_count": sum(s["failed_count"] for s in stages),
            "skipped_count": sum(s["skipped_count"] for s in stages),
            # Rows written before "off" existed have no off_count.
            "off_count": sum(s.get("off_count", 0) for s in stages),
            "seconds_count": len(success),
            "mean_seconds": _mean(success),
            "failed_seconds_count": failed_attempts,
            "mean_failed_seconds": _ratio(sum(failed), failed_attempts),
        }
    return result


_SESSION_COLUMNS = (
    "session_id",
    "run_id",
    "started_at",
    "finished_at",
    "outcome",
    *SessionMetadata.__dataclass_fields__,
    "app_version",
    "git_commit",
    "git_dirty",
)
# Per-stage export: total seconds across attempts; other counts are derivable.
_STAGE_COLUMNS = ("outcome", "seconds", "attempts", "failed_count")
EXPORT_COLUMNS = (
    *_SESSION_COLUMNS,
    *(f"stage_{stage}_{field}" for stage in STAGES for field in _STAGE_COLUMNS),
    "issues",
)


def _export_row(row: _StoredRow) -> ExportRow:
    """Stable CSV-ready values. Issues use sorted JSON objects with counted codes.

    None is retained for csv.writer to render as an empty cell. Values are raw;
    the CSV writer in settings_gui escapes spreadsheet formulas.
    """
    result = {key: row[key] for key in _SESSION_COLUMNS}
    for stage in STAGES:
        for field in _STAGE_COLUMNS:
            result[f"stage_{stage}_{field}"] = row["stages"].get(stage, {}).get(field)
    for key, value in result.items():
        if type(value) is float:
            result[key] = round(value, 3)  # Millisecond precision.
    result["issues"] = json.dumps(row["issues"], sort_keys=True, separators=(",", ":"))
    return result


_singleton = None
_singleton_lock = threading.Lock()


def get_usage_stats() -> UsageStatsService:
    """Return the process-wide service without doing disk work on this caller."""
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = UsageStatsService()
        return _singleton
