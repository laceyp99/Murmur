import json
import threading

import numpy as np

import src.logger as logger_module
from src.audio import AudioData
from src.llm_postprocess import CLEANUP_VERSION
from src.logger import DataLogger


class FakeConfig:
    enable_logging = True


def make_audio_data():
    return AudioData(
        audio=np.zeros(1600, dtype=np.float32),
        sample_rate=16000,
        duration=0.1,
    )


def read_single_entry(log_dir):
    [entry_line] = (
        (log_dir / "transcriptions.jsonl").read_text(encoding="utf-8").splitlines()
    )
    return json.loads(entry_line)


def test_data_logger_writes_ollama_cleanup_pair(monkeypatch, tmp_path):
    monkeypatch.setattr(logger_module, "get_config", lambda: FakeConfig())
    data_logger = DataLogger(log_dir=tmp_path)

    data_logger.log(
        make_audio_data(),
        "Hello, world.",
        cleanup_input="hello world",
        cleanup_status="success",
        cleanup_model="cleanup-model",
        session_id="session-1",
    )

    entry = read_single_entry(tmp_path)
    assert entry == {
        "session_id": "session-1",
        "audio_file": entry["audio_file"],
        "cleanup_input": "hello world",
        "transcription": "Hello, world.",
        "cleanup_status": "success",
        "cleanup_model": "cleanup-model",
        "cleanup_version": CLEANUP_VERSION,
    }
    assert (tmp_path / "audio" / entry["audio_file"]).is_file()


def test_training_write_failure_omits_private_data(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(logger_module, "get_config", lambda: FakeConfig())
    data_logger = DataLogger(log_dir=tmp_path)

    def fail(path, audio):
        raise OSError(f"private audio at {path}")

    monkeypatch.setattr(data_logger, "_save_wav", fail)
    assert data_logger.log(make_audio_data(), "private dictation") is None
    output = capsys.readouterr().out
    assert "Failed to save training data. exception=OSError" in output
    assert "private" not in output
    assert str(tmp_path) not in output


def test_data_logger_omits_cleanup_labels_when_ollama_off(monkeypatch, tmp_path):
    monkeypatch.setattr(logger_module, "get_config", lambda: FakeConfig())
    data_logger = DataLogger(log_dir=tmp_path)

    data_logger.log(
        make_audio_data(),
        "Hello world.",
        cleanup_input="Hello world.",
        cleanup_status="off",
    )

    entry = read_single_entry(tmp_path)
    assert entry["session_id"] is None
    assert entry["cleanup_status"] == "off"
    assert entry["cleanup_model"] is None
    assert entry["cleanup_version"] is None


def test_storage_summary_counts_existing_logged_files_without_creating_dir(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(logger_module, "get_config", lambda: FakeConfig())
    log_dir = tmp_path / "training_data"
    data_logger = DataLogger(log_dir=log_dir)

    empty_summary = data_logger.get_storage_summary()

    assert empty_summary.file_count == 0
    assert empty_summary.total_bytes == 0
    assert not log_dir.exists()

    audio_dir = log_dir / "audio"
    audio_dir.mkdir(parents=True)
    (audio_dir / "sample.wav").write_bytes(b"12345")
    (log_dir / "transcriptions.jsonl").write_text("{}", encoding="utf-8")
    (log_dir / "unrelated.tmp").write_text("ignored", encoding="utf-8")

    summary = data_logger.get_storage_summary()

    assert summary.file_count == 2
    assert summary.total_bytes == 7


def start_blocked_log(data_logger):
    """Start a log() call that pauses after writing its WAV, past the enabled check."""
    wav_written = threading.Event()
    release = threading.Event()
    save_wav = data_logger._save_wav

    def blocking_save_wav(path, audio_data):
        save_wav(path, audio_data)
        wav_written.set()
        assert release.wait(timeout=5)

    data_logger._save_wav = blocking_save_wav
    log_thread = threading.Thread(
        target=data_logger.log, args=(make_audio_data(), "Hello.")
    )
    log_thread.start()
    assert wav_written.wait(timeout=5)
    return log_thread, release


def run_while_log_blocked(data_logger, action):
    log_thread, release = start_blocked_log(data_logger)
    action_thread = threading.Thread(target=action)
    action_thread.start()

    action_thread.join(timeout=0.2)
    assert action_thread.is_alive(), "action returned while a write was in progress"

    release.set()
    log_thread.join(timeout=5)
    action_thread.join(timeout=5)
    assert not log_thread.is_alive()
    assert not action_thread.is_alive()


def test_purge_waits_for_in_progress_log_and_deletes_it(monkeypatch, tmp_path):
    monkeypatch.setattr(logger_module, "get_config", lambda: FakeConfig())
    log_dir = tmp_path / "training_data"
    data_logger = DataLogger(log_dir=log_dir)

    run_while_log_blocked(data_logger, data_logger.purge_all)

    assert not log_dir.exists()


def test_disable_waits_for_in_progress_log_and_blocks_later_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(logger_module, "get_config", lambda: FakeConfig())
    data_logger = DataLogger(log_dir=tmp_path)

    run_while_log_blocked(data_logger, lambda: data_logger.set_enabled(False))

    assert data_logger.get_entry_count() == 1
    assert data_logger.log(make_audio_data(), "After disable.") is None
    assert data_logger.get_entry_count() == 1
    assert len(list((tmp_path / "audio").glob("*.wav"))) == 1
