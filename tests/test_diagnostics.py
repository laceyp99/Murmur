import logging
from concurrent.futures import ThreadPoolExecutor

import pytest

from src import diagnostics


@pytest.fixture(autouse=True)
def log_path(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    diagnostics.configure(enabled=False, debug=False)
    yield tmp_path / "murmur" / "logs" / "murmur.log"
    diagnostics.configure(enabled=False, debug=False)


def test_console_and_file_levels_can_change_during_recording(log_path, capsys):
    diagnostics.info("Starting")
    diagnostics.debug("Hidden")
    assert not log_path.parent.exists()

    diagnostics.configure(enabled=True, debug=False)
    diagnostics.debug("Hidden")
    diagnostics.info("Recording", device="cpu")
    diagnostics.configure(enabled=True, debug=True)
    diagnostics.debug("Segment", segment_id=3, duration_s=0.5)
    diagnostics.warning("Retry", attempts=2)
    diagnostics.configure(enabled=False, debug=True)
    diagnostics.error("Stopped")
    diagnostics.debug("Hidden")

    assert capsys.readouterr().out.splitlines() == [
        "Starting",
        "Recording device=cpu",
        "Warning: Retry attempts=2",
        "Error: Stopped",
    ]
    assert [line.split(" ", 2)[2] for line in log_path.read_text().splitlines()] == [
        "INFO Recording device=cpu",
        "DEBUG Segment segment_id=3 duration_s=0.50",
        "WARNING Retry attempts=2",
    ]


def test_private_inputs_and_library_records_are_excluded(log_path, capsys):
    diagnostics.configure(enabled=True, debug=True)
    secret_error = type("PrivateException", (ValueError,), {})
    for emit in (
        diagnostics.info,
        diagnostics.debug,
        diagnostics.warning,
        diagnostics.error,
    ):
        emit(
            "Event",
            exception=secret_error("private exception detail"),
            transcript="private dictation",
            vocabulary=["private name"],
            audio=b"private audio",
            device="private device",
            attempts="private attempts",
            success="private status",
            elapsed_s=10**5000,
            segment_id=10**5000,
            count=2,
        )
    logging.getLogger("src.diagnostics.library").warning("private library record")
    streams = capsys.readouterr()
    assert streams.err == ""
    assert streams.out.splitlines() == [
        "Event exception=ValueError count=2",
        "Warning: Event exception=ValueError count=2",
        "Error: Event exception=ValueError count=2",
    ]
    lines = log_path.read_text().splitlines()
    assert len(lines) == 4
    assert all(
        line.split(" ", 3)[3] == "Event exception=ValueError count=2" for line in lines
    )


def test_rotation_and_deletion_preserve_unrelated_files_and_consent(
    log_path, monkeypatch
):
    monkeypatch.setattr(diagnostics, "_MAX_BYTES", 64)
    diagnostics.configure(enabled=True, debug=True)
    for index in range(10):
        diagnostics.debug("One event per file", count=index)
    backups = [log_path.with_suffix(f".log.{n}") for n in range(1, 5)]
    assert set(log_path.parent.iterdir()) == {log_path, *backups}
    assert "count=9" in log_path.read_text()
    assert "count=5" in backups[-1].read_text()

    other = log_path.with_suffix(".log.notes")
    other.write_text("keep")
    diagnostics.delete_logs()
    assert list(log_path.parent.iterdir()) == [other]
    diagnostics.debug("Still enabled")
    assert "Still enabled" in log_path.read_text()


def test_missing_appdata_never_writes_to_working_directory(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.delenv("APPDATA")
    monkeypatch.chdir(tmp_path)
    diagnostics.configure(enabled=True, debug=True)
    diagnostics.info("Starting")
    assert capsys.readouterr().out == "Starting\n"
    assert not (tmp_path / "murmur").exists()
    with pytest.raises(OSError, match="application data directory"):
        diagnostics.delete_logs()


@pytest.mark.parametrize("method", ["_open", "doRollover"])
def test_unwritable_files_do_not_interrupt_output_or_leak_errors(
    method, monkeypatch, capsys
):
    def fail(_handler):
        raise OSError("private path")

    monkeypatch.setattr(diagnostics, "_MAX_BYTES", 64)
    monkeypatch.setattr(diagnostics.RotatingFileHandler, method, fail)
    diagnostics.configure(enabled=True, debug=True)
    diagnostics.debug("Long enough to trigger rotation")
    diagnostics.info("Recording")
    output = capsys.readouterr()
    assert output.out == "Recording\n"
    assert output.err == ""


def test_failed_delete_reports_error_and_restores_logging(log_path, monkeypatch):
    diagnostics.configure(enabled=True, debug=False)
    diagnostics.info("Before")
    with monkeypatch.context() as patch:

        def fail(*_args, **_kwargs):
            raise PermissionError

        patch.setattr(type(log_path), "unlink", fail)
        with pytest.raises(PermissionError):
            diagnostics.delete_logs()
    diagnostics.info("After")
    assert "After" in log_path.read_text()


def test_concurrent_reconfiguration_keeps_each_event_once(log_path):
    def worker(index):
        diagnostics.configure(enabled=True, debug=bool(index % 2))
        diagnostics.info("Recording", count=index)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(worker, range(40)))
    lines = log_path.read_text().splitlines()
    assert sorted(int(line.split("count=")[1]) for line in lines) == list(range(40))
