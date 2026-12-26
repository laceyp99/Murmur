# Getting Started

murmur is a Windows-first desktop application. It records microphone audio,
keeps the complete recording in memory, performs local Whisper transcription,
and copies the final text to the system clipboard. The live VAD and
transcription workers reduce the amount of work left after the stop hotkey, but
the full recording remains available as a fallback.

## Requirements

| Requirement | Purpose | Required? |
| --- | --- | --- |
| Windows 10 or 11 | Global hotkeys, tray integration, and Windows media features | Yes |
| [uv](https://docs.astral.sh/uv/) | Installs Python 3.12 and the locked dependencies for source installs | Source installs only |
| Microphone | Audio capture through `sounddevice` | Yes |
| NVIDIA GPU and CUDA-enabled PyTorch | Faster Whisper inference | Optional; CPU fallback is supported |
| Ollama server and configured model | Final punctuation/correction pass | Optional; local cleanup remains available |

murmur's Whisper inference is local after the model is available. Installing
Python packages and downloading a Whisper model may require internet access.
Ollama defaults to `http://localhost:11434`; configuring a remote Ollama
endpoint sends the final transcript to that endpoint.

## Install the packaged app

Download `murmur-win-Setup.exe` from the
[latest GitHub Release](https://github.com/laceyp99/murmur/releases/latest) and
run it. Setup installs murmur for the current user in `%LOCALAPPDATA%\murmur`
without administrator rights and adds Desktop and Start Menu shortcuts. Setup is
not code signed, so Windows SmartScreen may ask for confirmation the first time
(**More info > Run anyway**).

Packaged releases use CPU-only PyTorch and need no separate Python or FFmpeg
installation. The first launch can download the configured Whisper model if it
is not already in the user's cache. The rest of this page covers running from
source for development.

### Updates

Installed copies update from GitHub Releases. The settings window header shows
the running version and **Check for updates** on every tab. murmur checks only
when you click it. The check and download run in the background and never block
dictation; if the check fails, for example while offline, murmur reports it and
keeps the current version. The check contacts only this repository's public
GitHub Releases, without a token or any user data.

When a release finishes downloading, the tray menu shows **Restart to update**.
It is unavailable while recording or transcribing. Choosing it stops the hotkey,
shuts murmur down normally, installs the update, and relaunches. If you never
choose it, the update installs the next time murmur starts.

Updates and uninstall replace only the application folder. Settings, statistics,
vocabulary, and opted-in training data in `%APPDATA%\murmur` are kept. Uninstall
also removes this install's **Start with Windows** entry. Source checkouts and
manually copied builds show the button as unavailable, and their console shows
a harmless `VelopackApp: Error loading manager/locator: NotInstalled` line at
startup.

## Install from source

Run these commands from a PowerShell window in the repository root:

```powershell
uv sync --extra dev
```

This creates `.venv` with Python 3.12 (from `.python-version`), murmur, its
development tools, and CPU-only PyTorch, all at the versions in `uv.lock`. Run
it again after pulling changes to `pyproject.toml` or `uv.lock`.

For an NVIDIA GPU, swap the default `cpu` torch group for `cu126` (NVIDIA
driver 560 or newer):

```powershell
uv sync --extra dev --no-default-groups --group cu126
```

`uv run` syncs the default groups first, which would put CPU torch back. In a
GPU setup, run commands with `uv run --no-sync`, or set `UV_NO_SYNC=1` for the
shell. Confirm a CUDA setup before launching if GPU use is expected:

```powershell
uv run --no-sync python -c "import torch; print('torch', torch.__version__); print('cuda build', torch.version.cuda); print('cuda available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"
```

## Optional Ollama setup

Ollama is enabled by default, but it is not required for the core
record-transcribe-copy workflow. Install Ollama separately and pull the model
matching the default settings:

```powershell
ollama pull qwen3.5:4b
```

Start Ollama using its desktop service or with `ollama serve`. If the service,
model, or request is unavailable, murmur keeps the locally cleaned transcript
and continues finalization. To use another installed model, pick it under
**Settings > LLM Cleanup > Ollama model**. **Test Ollama Connection** checks the
endpoint and model.

## Launch

The supported launch options all call the same `src.main:main` entry point:

```powershell
# Visible console
uv run run.py

# Background process without a console window
.venv\Scripts\pythonw.exe run.py

# Installed console script
uv run murmur

# Python module form
uv run python -m src
```

`run_background.vbs` is the convenience launcher for the background mode. It
prefers `.venv\Scripts\pythonw.exe` for source development, then uses
`dist\murmur\murmur.exe` when a packaged build exists, and finally falls back
to `pythonw.exe` from `PATH`.

A non-editable installation (`python -m pip install .` or a built wheel) can
launch with `murmur` or `python -m src` from outside the repository. The runtime
logo is included at `src/resources/icon.png`. Python-mode **Start with Windows**
uses the installed environment's `pythonw.exe -m src`; the frozen release uses
its executable. Source development autostart relies on the editable install that
`uv sync` creates.

## Releases

Change `project.version` in `pyproject.toml` to a version greater than the base
branch. Use `X.Y.Z` or `X.Y.Z.W` integers, each at most 65535, so the same version
works in Windows exe resources. Pre-release suffixes such as `-beta` and build
suffixes such as `+build` are rejected.

Add a matching `## [x.y.z] - YYYY-MM-DD` section in `CHANGELOG.md` with a valid
date and user-facing notes under headings such as `### Added` or `### Fixed`.
Keep the empty `## [Unreleased]` section at the top. The PR release check requires
both the version bump and matching notes, except for the `skip-release` label or
Conventional Commit title types `test`, `ci`, `docs`, `style`, `chore`, and
`build`. A `build` change that should ship right away still bumps the version
itself; otherwise it ships with the next release.

On each merge to `main`, the release workflow reads `project.version`. If its
`v<version>` tag does not exist, it builds the Windows app with CPU-only Torch,
packs it with Velopack's `vpk pack --runtime win-x64`, and publishes a GitHub
Release. The installer and updater match the 64-bit app and keep the existing
`win` update channel. The release
carries the Setup installer, the full update package, a delta update from the
previous release, and that version's changelog section as notes. Existing tags
are skipped. A failed build publishes nothing, so the next push to `main`
retries. The workflow installs the `vpk` version matching the `velopack==` pin in
`pyproject.toml`, so upgrading Velopack is a single pin change.

```mermaid
flowchart LR
    PR[Version bump and changelog] --> Check[PR release check]
    Check --> Main[Merge to main]
    Main --> Tag{Version tag exists?}
    Tag -->|Yes| Skip[Skip]
    Tag -->|No| Build[Build and self-check]
    Build --> Pack[vpk pack for win-x64 with delta]
    Pack --> Release[Tag and GitHub Release]
```

TODO(GPU builds): CUDA builds exceed GitHub's 2 GiB release asset limit and need
another host, such as Cloudflare R2, read through Velopack's `HttpSource`. Unlike
`GithubSource`, `HttpSource` adds a random per-install ID (`stagingId`) to every
update check. Decide how to avoid sending it before adding a GPU feed. Tracked
in [#101](https://github.com/laceyp99/murmur/issues/101).

## Build a packaged release

The packaged release keeps the Python source workflow above unchanged while
providing a standalone Windows application folder. Build it from the repository
root with PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

The script runs `uv sync --locked` to install the `packaging` extra and CPU-only
Torch into `.venv`, keeping any dev tools already there. It then generates
Windows icon and version resources, builds murmur, and runs a packaged dependency
self-check. The first build can take several minutes because Whisper, Torch, and
their native libraries are analyzed.

The build is written to `dist\murmur\`. Keep that directory together and
launch `murmur.exe` from it for local testing; do not move the executable out of
the folder. For daily use, install from a GitHub Release instead (see
[Install the packaged app](#install-the-packaged-app)), because only installed
copies can update.

For repeat local builds after dependencies are installed, skip the install step:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1 -SkipInstall
```

### Local GPU build

Releases ship CPU-only Torch, so Settings shows **Device** locked to `cpu`.
To run Whisper on an NVIDIA GPU before GPU releases exist,
build and install a CUDA package locally:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1 -Gpu
```

`-Gpu` needs the `vpk` CLI at the version of the `velopack==` pin in
`pyproject.toml`. If `vpk` is missing, the script stops before building and
prints the install command for that version.

`-Gpu` builds from a separate `.venv-gpu`, so the development `.venv` keeps its
own Torch build. It syncs the `cu126` torch group (NVIDIA driver 560 or newer)
into `.venv-gpu`, stops if Torch lacks CUDA support, and packs the build with `vpk` on
the `win-gpu` channel. Install it with the Setup program in `releases-gpu\`.

The channel keeps the updater from swapping the GPU build for a CPU release.
GitHub Releases only publish the default channel, so a `win-gpu` install finds
no updates. To update, pull the latest `main` and run the build again. Both
builds install to the same folder, so uninstall the CPU version from Windows
Settings before the first GPU install. Settings and statistics in
`%APPDATA%\murmur` are kept.

For maintainers investigating a packaged app that fails to load its model,
see [Diagnose packaged model loading](troubleshooting.md#diagnose-packaged-model-loading-maintainers).

## First launch

```mermaid
flowchart TB
    Launch["Launch murmur"] --> AppIdentity["Set Windows app identity"]
    AppIdentity --> LoadConfig["Load config from %APPDATA%\\murmur\\config.json"]
    LoadConfig --> ConfigState{"Config present and valid?"}
    ConfigState -->|no file| CreateDefaults["Create default config"]
    ConfigState -->|invalid JSON or shape| BackupConfig["Back up as config.corrupt-*.json"]
    BackupConfig --> CreateDefaults
    ConfigState -->|yes| ValidateFields["Validate saved field types and ranges"]
    ValidateFields -->|valid| UseConfig["Merge saved values with defaults"]
    ValidateFields -->|invalid fields| RepairFields["Back up original; reset invalid fields and retain Settings banner"]
    RepairFields --> UseConfig
    CreateDefaults --> Resources["Initialize recorder, workers, and transcriber"]
    UseConfig --> Resources
    Resources --> Whisper["Preload Whisper model"]
    Whisper --> Autostart["Sync enabled or disabled Windows autostart; continue on failure"]
    Autostart --> Register["Register global hotkey"]
    Register --> Active{"Preferred or default shortcut active?"}
    Active -->|no| Settings["Open Settings for recovery"]
    Settings --> Tray
    Active -->|yes| OllamaCheck{"Ollama enabled and preload enabled?"}
    OllamaCheck -->|yes| WarmOllama["Start background Ollama warmup"]
    OllamaCheck -->|no| Tray["Run system tray loop"]
    WarmOllama --> Tray
```

The first launch downloads the selected Whisper model if it is not already in
Whisper's user cache. Ollama warmup runs in the background after the hotkey is
registered, so a slow or unreachable endpoint does not delay dictation or the
tray. It checks for an installed model but does not download one. Each recording
start repeats the warmup so the model is loaded by the time you stop. If the
configured hotkey cannot be registered, murmur tries `Ctrl+Shift+Space`
without changing your preference. If neither works, Settings opens so you
can [retry or change the shortcut](settings-and-privacy.md#shortcut-recovery).

## Record a transcript

1. Wait for the murmur icon in the Windows system tray.
2. Press `Ctrl+Shift+Space` (or the configured hotkey) to start a recording.
3. Wait for the pill's row of dots above the taskbar, then speak normally. The
   dots become bars that follow your voice, and a timer on the left shows the
   recording time. In the last 15 seconds before the maximum duration, the
   timer turns amber and counts down.
4. Press the hotkey again to stop. The pill switches to a loading spinner with
   `Transcribing`, then `Cleaning up` while optional Ollama cleanup runs.
   The configured maximum duration also stops recording automatically.
5. Wait for `Copied to clipboard`. If the pill says `Couldn't copy`, click the
   clockwise arrow to [retry the copy](troubleshooting.md#clipboard-copy-failed).
6. Paste with `Ctrl+V` in the target application.

Pauses in your speech do not stop the recording; use the hotkey when you are done.

### Cancel or exit

If you change your mind before recording starts, press the hotkey again to
cancel the pending recording. Opening the microphone can take a moment;
live worker setup and optional media pausing happen after capture starts.

During recording or processing, click the pill's **X** or choose **Cancel
dictation** from the tray menu to discard the dictation. Choosing **Exit** also
discards unfinished dictation, restores playback murmur paused, and quits.

Cancelled dictation leaves your clipboard unchanged and is not saved to training
data. If result delivery has already begun, it may still finish copying and
saving. An active model call can delay the next recording or quitting. See
[Cancellation](pipeline.md#cancellation) for the detailed behavior.

### Recording feedback

The recording pill appears after the microphone starts successfully. A failed
start shows a short error instead. Other errors, such as `No speech detected`,
also appear in the pill.

A green check means the text is on your clipboard. When the copied text has a
caveat, the pill names it for about 2 seconds:

| Pill | Meaning |
| --- | --- |
| `Copied; mic disconnected` | The microphone stopped mid-recording. Text after that point is missing. |
| `Copied; stopped at 5 min limit` | Recording reached `max_recording_duration`. The pill shows your limit. |
| `Copied; some audio lost` | Microphone input overflowed, so parts of the audio are missing. |
| `Copied without cleanup` | Ollama cleanup failed or was unavailable, so you got the locally cleaned text. |

Review the text before pasting after any of these. Missing audio cannot be
recovered by offline transcription. Most amber errors disappear after about
three seconds. **Couldn't copy** stays available for up to 15 seconds. Hover
over the arrow for **Retry copy** or the X for **Discard transcription**.
Retry before starting another dictation. Starting one discards the pending text.

If murmur cannot register your saved hotkey, it tries
`ctrl+shift+space` at startup and keeps your preferred shortcut for the next
launch. An amber pill shows `Using temporary shortcut ctrl+shift+space` for
about 5 seconds. See
[shortcut recovery](settings-and-privacy.md#shortcut-recovery) for next steps.

By default, the microphone opens on the hotkey and closes between recordings.
If your first words get cut off, turn on **Settings > General > Keep microphone
ready** and restart. Optional media pausing runs after capture starts, so a
little background playback may enter the opening audio.

The overlay stays enabled and leaves focus in your application. For background
troubleshooting, enable
[diagnostic logs](settings-and-privacy.md#diagnostic-logs) before reproducing the issue.

## Development checks

The project uses Ruff, ty, and pytest:

```powershell
uv sync --locked --extra dev
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
```

`--locked` fails, as it does in CI, when `uv.lock` is out of date with
`pyproject.toml`. After changing dependencies, run `uv lock` and commit the
updated `uv.lock`.

After changing Python packaging or launch paths, also run the wheel check. CI
runs it on Windows for every pull request:

```powershell
uv run python tools\check_wheel_install.py
```

This builds a wheel with `uv build`, checks its runtime files, and installs it into a temporary
virtual environment outside the checkout. It runs `tools/check_installed_wheel.py`
with that environment's isolated interpreter to verify module and console launch
dispatch, the autostart command, logo loading, and ICO generation. Only Pillow
is installed alongside the wheel; the desktop runtime is replaced for this
check, so it does not start recording, register hotkeys, or write the registry.
Building and installing may require package-index access. The separate Windows
release build checks the frozen runtime dependencies.

To preview this documentation site, run MkDocs from the `docs` dependency group
in `pyproject.toml`:

```powershell
uv run --only-group docs mkdocs serve
```

Use `uv run --only-group docs mkdocs build --strict` to run the same build as
CI. `uv.lock` pins MkDocs and everything it depends on, so local and CI builds
match.

See the [pipeline documentation](pipeline.md) for implementation details and
the [settings and privacy guide](settings-and-privacy.md) for persistent data
and configuration behavior.
