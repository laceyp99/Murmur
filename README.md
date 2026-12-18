<div align="center">
  <img src="app/readme-logo.png" alt="murmur Logo" width="100%">
</div>

A lightweight Windows application that enables dictation anywhere on your
system. Press a global hotkey to record your voice, and murmur segments speech
in real time, transcribes with OpenAI's Whisper model running locally, and
copies the cleaned document to your clipboard when you stop.

## Documentation

The documentation site contains the complete setup, usage, configuration,
privacy, pipeline, and troubleshooting guides:

- [Getting Started](docs/getting-started.md)
- [Settings and Privacy](docs/settings-and-privacy.md)
- [Pipeline Documentation](docs/index.md)
- [Troubleshooting](docs/troubleshooting.md)

To preview the full MkDocs site locally from the repository root:

```powershell
uv run --only-group docs mkdocs serve
```

Then open [http://127.0.0.1:8000/](http://127.0.0.1:8000/).

## Features

- **Global Hotkey** - Works across all Windows applications
- **Local Inference** - Whisper runs locally; remote Ollama endpoints are opt-in
- **GPU Accelerated** - Fast transcription with CUDA support
- **Live VAD Segmentation** - Detects speech chunks while you are recording
- **Lower Stop Latency** - Starts serial Whisper work before you release the hotkey
- **Clipboard Integration** - Copies the final transcription automatically and offers [retry](docs/troubleshooting.md#clipboard-copy-failed) if copying fails
- **Auto-Pause Media** - Pauses playing media during recording
- **Recording Overlay** - A small pill shows your microphone level, processing, and the result, with controls to cancel dictation or retry a failed copy
- **System Tray** - Runs in the background with a status icon
- **Settings GUI** - Configure hotkey, model, and auto-start
- **Training Data Logging** - Optional local-only audio/transcript capture
- **Final LLM Cleanup** - Optional Ollama cleanup pass for punctuation and light correction
- **Local Vocabulary Overrides** - Use `user_vocab.json` for preferred spellings and names

## Quick Start

murmur supports Windows 10/11. A microphone is required; an NVIDIA GPU and
Ollama are optional.

To install, run `murmur-win-Setup.exe` from the
[latest release](https://github.com/laceyp99/murmur/releases/latest). Installed
copies update from **Settings > Check for updates**. See
[Install the packaged app](docs/getting-started.md#install-the-packaged-app).

To run from source, install [uv](https://docs.astral.sh/uv/) and run:

```powershell
uv sync --extra dev
uv run run.py
```

See [Getting Started](docs/getting-started.md) for CUDA installation, Ollama
setup, background launch, first-run behavior, and the recording flow.

To build the standalone Windows application folder with PyInstaller:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

The validated output is written to `dist\murmur\` for local testing. See
[Build a packaged release](docs/getting-started.md#build-a-packaged-release) for
requirements and repeat-build instructions.

See [Releases](docs/getting-started.md#releases) for version bumps and release notes.

## Development

Run the project checks with uv:

```powershell
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```

See the [development and documentation instructions](docs/getting-started.md#development-checks)
for the MkDocs build command.
