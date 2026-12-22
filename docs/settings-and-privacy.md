# Settings And Privacy

murmur exposes user-facing settings through the **Settings** item in the
system-tray menu. The window is owned by a persistent CustomTkinter UI thread;
the tray callback places a request on that thread instead of creating a second
independent UI loop. The same thread draws the
[recording overlay](pipeline.md#recording-overlay).

## Settings workflow

```mermaid
flowchart LR
    Tray["Tray: Settings"] --> Request["Queue show request"]
    Request --> UI["Persistent CustomTkinter UI thread"]
    UI --> Existing{"Settings window already open?"}
    Existing -->|yes| Focus["Focus existing window"]
    Existing -->|no| Open["Create tabbed settings window"]
    Open --> Recovery{"Settings repaired at startup?"}
    Recovery -->|yes| Banner["Show one-row repair banner with Details and Dismiss"]
    Recovery -->|no| Edit["Edit unsaved values"]
    Banner --> Edit
    Focus --> Edit
    Edit --> Action{"User action"}
    Action -->|Change hotkey while idle| Capture["Listen for a shortcut without starting dictation"]
    Capture -->|Invalid| Capture
    Capture -->|Cancel or lose focus| Edit
    Capture -->|Valid| Preview["Show the new shortcut until Save"]
    Preview --> Edit
    Action -->|Cancel or close| Discard["Discard UI changes"]
    Action -->|Reset This Tab| Reset["Reset only current tab"]
    Reset --> Edit
    Action -->|Refresh microphones| Refresh["Reinitialize PortAudio after capture closes"]
    Refresh --> Edit
    Action -->|Test microphone| MicTest["Meter the selected input for up to 30 s"]
    MicTest -->|Stop, close, timeout, or unplug| Edit
    MicTest -->|Hotkey starts dictation| Yield["End the test, then record"]
    Yield --> Edit
    Action -->|Test Ollama| AsyncTest["Run endpoint/model check in worker"]
    AsyncTest --> Result["Poll result on UI thread"]
    Result --> Edit
    Action -->|Save| Validate["Validate language, numeric values, and Ollama fields"]
    Validate -->|invalid| Edit
    Validate -->|valid| Try["Try shortcut while idle and omit it from the save if unavailable"]
    Try --> Autostart["Read Windows startup state and apply requested choice"]
    Autostart -->|failure| Error["Show error; keep Settings open"]
    Error --> Edit
    Autostart -->|success| Write["Atomically write config.json"]
    Write -->|failure| Rollback["Restore previous Windows startup state; report rollback failure"]
    Rollback --> Error
    Write -->|success| Runtime["Apply diagnostic, training data and statistics settings"]
    Runtime --> Registered{"Preferred shortcut active?"}
    Registered -->|no| Retry["Explain shortcut status and keep Settings open"]
    Retry --> Edit
    Registered -->|yes| Restart{"Restart-required values changed?"}
    Restart -->|yes| Notice["Save and show restart notice"]
    Restart -->|no| Close["Save and close"]
    Notice --> Close
```

## Settings tabs

| Tab | Controls | Runtime effect |
| --- | --- | --- |
| General | Hotkey, microphone, keep microphone ready, Windows startup, media pause | Hotkey changes apply immediately while idle. Microphone preference applies at the next recording. Keeping the microphone ready requires restart. Media pause and startup settings apply without a restart. |
| VAD | Aggressiveness, speech padding, silence-to-stop duration | Applied to the VAD workers created for recordings; the UI requests a restart after changes. |
| Transcription | Whisper model, device, language, maximum recording duration | Used by startup-created recorder/transcriber components; restart after changes. |
| LLM Cleanup | Enablement, endpoint, model, timeout, preload, connection test | The final pass is optional; endpoint/model/preload changes require restart according to the UI notice. |
| Data Privacy | Diagnostics, training data and separate delete actions | Diagnostic changes apply on save. Training data settings apply to subsequent finalizations. Deletion is immediate after confirmation. |
| Statistics | Local collection, refresh, CSV export, delete session history | Collection changes apply to the next session. Existing sessions retain their start-time choice. History is shared across worktrees under the same Windows account. |

Numeric controls have both a slider and an editable number field. Values are
clamped to the configured bounds when displayed or saved. Non-numeric or
non-finite input blocks Save, restores that field's persisted value in the UI,
and leaves `config.json` unchanged. Reset controls change only the current UI
state until Save is pressed.

Use Settings for normal configuration changes. It checks entries before saving
and tells you when a restart is required. The sample rate is an advanced setting
that defaults to 16,000 Hz and is not exposed in the window. See
[Advanced manual configuration](#advanced-manual-configuration) if you need to
change it.

On CPU-only builds, **Transcription > Device** shows only `cpu` and is disabled.
Resetting the tab or saving other settings preserves the saved device preference.

**Microphone** offers System default and the available input devices. Refresh
reinitializes the audio backend and updates the list after plugging in a device.
If a recording is active, the refresh waits until its stream closes. Under the
menu, Settings shows the microphone currently in use, or the one that would be
tried next when no stream is open. If the preferred microphone is missing or
fails to open, Murmur tries the current Windows default and keeps the saved
preference. With **Keep microphone ready** on, Murmur checks for new Windows
inputs while the preferred microphone is missing and the fallback is idle.
When the input count increases, Murmur refreshes the list and retries the
saved microphone. It waits for any recording to finish first. If the microphone
disconnects during dictation and you reconnect it before the next recording,
the first hotkey can take a moment to refresh the input list. If the count
stays the same, or the device still shows as unavailable, click Refresh. An
unexpected stream stop also queues a backend refresh after capture closes.
If neither input can open, Murmur reports an error and the hotkey remains usable
for another attempt after the input problem is fixed.

**Test microphone** checks the selected input before you save it. The line
under the meter names the device being tested and says when Murmur fell back
to another one, as dictation would. Picking another
device restarts the test. The test stops after 30 seconds, when you click
**Stop test**, when you close Settings, or when the device disconnects.
Pressing the dictation hotkey ends the test and starts recording, and the test
button stays unavailable until capture finishes. Test audio only moves the
meter; Murmur does not transcribe, save, or send it, and it does not count
toward statistics or touch the clipboard.

**Keep microphone ready** is off by default. Turn it on if the opening words get
cut off when you speak right after the hotkey. Murmur then keeps the microphone
open while it runs, so the Windows microphone indicator stays on. Idle audio is
discarded and never reaches VAD, transcription, or training-data logging. If
the microphone does not start within three seconds at launch, Murmur falls back
to opening it on each hotkey press. Refresh closes the idle stream until the
next recording. A disconnect triggers one background reopen. A microphone test pauses
the idle stream and reopens it when the test ends. A new microphone choice
takes effect at the next hotkey press.

## Dictation shortcut

While idle, select **General → Hotkey → Change**. Press a modifier such as Ctrl
or Alt with another key, or F1–F24 alone. Release to preview. **Save** applies
the shortcut immediately. Closing without saving keeps the old shortcut.

Press Esc, select **Cancel** or click elsewhere to stop capture. Alt+Tab
counts as a shortcut. Murmur warns about common conflicts such as Ctrl+C
but can’t detect them all.

## Shortcut recovery

**General → Hotkey** shows your preferred shortcut. If it fails at startup,
murmur tries the default once and keeps your preference for the next launch.
The banner tells you which shortcut works now.

If neither works, Settings opens automatically. Click **Save** to try again
or select **Change** to record another shortcut and save.
You can reopen Settings from the tray at any time.

If registration fails on Save, other valid changes still apply. Settings
stays open and any working shortcut stays active. If none was active, murmur
tries the default next, unless you already tried it.

During recording or processing, finish the dictation before changing
shortcuts. Click **Save** again once murmur is idle.

## Persistent configuration

The configuration file is `%APPDATA%\murmur\config.json`. murmur creates the
directory and file on first launch. Missing keys receive values from
`DEFAULT_CONFIG`. If the file is malformed, invalid UTF-8, or not a JSON object,
murmur copies it to a timestamped `config.corrupt-*.json` backup, writes defaults,
and keeps a repair notice for the next time you open Settings during that run.

Before runtime components start, murmur also checks the types and numeric ranges
of saved settings. Invalid fields return to their defaults while valid settings
and unknown keys are preserved. The original file is backed up using the same
`config.corrupt-*.json` naming pattern. A one-row amber banner above the Settings
tabs says what happened, such as `Hotkey reset` with the old and new value, or
`3 settings repaired` with their names. When there is more than one repair
or a backup file, **Details** opens a
small window listing each setting's saved value and its replacement, the backup
file name, and an **Open folder** button. Closing Settings without dismissing the
banner keeps it for the next Settings visit during the same app run. **Dismiss**
clears the notice without saving or changing settings. The banner does not open
Settings automatically.

Diagnostic logging, debug details and training data logging each require
the JSON boolean `true`. Strings and numeric values do not enable them.
An invalid saved `ollama_enabled` value disables Ollama cleanup rather than
restoring its enabled default, so recovery cannot enable transcript delivery to
a configured endpoint. Missing values still use the normal default.

The active file stays in place until the replacement is written successfully,
so a failed repair can be retried on the next launch. Blank Ollama endpoint and
model fields are allowed while Ollama cleanup is disabled.

Saved sample rates must be integers from 8,000 to 96,000 Hz. Recording limits
must be finite numbers from 30 to 1,800 seconds; fractional seconds are supported.
VAD values and Ollama timeouts use the bounds shown in Settings. Out-of-range
saved values reset to defaults rather than being clamped.

### Advanced manual configuration

Prefer Settings for supported controls. If you need to edit `config.json`
directly, exit murmur first, edit the file, then relaunch. Closing only the
Settings window is not enough: murmur keeps configuration in memory and does
not reload external edits while running. A later Settings save can overwrite
manual edits made during that run. Invalid saved fields are repaired on launch
and the original file is backed up; review any repair banner in Settings.

The current default values are:

```json
{
  "hotkey": "ctrl+shift+space",
  "model": "small",
  "device": "cuda",
  "microphone": null,
  "keep_microphone_ready": false,
  "language": null,
  "sample_rate": 16000,
  "vad_aggressiveness": 1,
  "vad_padding_ms": 220,
  "vad_silence_duration_ms": 400,
  "max_recording_duration": 300,
  "enable_logging": false,
  "diagnostic_logging": false,
  "diagnostic_debug": false,
  "enable_statistics": true,
  "start_with_windows": true,
  "pause_media_while_recording": true,
  "logging_consent_updated_at": null,
  "logging_consent_source": null,
  "ollama_enabled": true,
  "ollama_endpoint": "http://localhost:11434",
  "ollama_model_name": "qwen3.5:4b",
  "ollama_timeout_seconds": 15,
  "ollama_preload_model": true,
  "speaker_names": ["Pat"]
}
```

The recording overlay is always enabled. Murmur ignores the old
`show_recording_overlay` setting. It draws the bars from microphone loudness
in memory and never logs, saves, or sends those levels.

After a [failed copy](troubleshooting.md#clipboard-copy-failed), Murmur holds
one transcript in memory for a 15-second retry window. A retry already in
progress can finish after the window closes. Only opt-in
training data logging saves a separate copy to disk.

The settings save operation writes a temporary file and replaces the config
atomically. Windows autostart is stored in the current user's
`Software\Microsoft\Windows\CurrentVersion\Run` key. A packaged app registers
its own `murmur.exe`; a Python install registers the same environment's
`pythonw.exe -m src`. Source development requires an editable install so the
module is available outside the checkout.

Every Settings save reconciles **Start with Windows** before writing the config,
including an unchanged disabled choice that may have a stale startup entry.
When startup is already disabled and remains disabled, no registry write is
needed, so a read-only Run key does not prevent saving other settings.
If Windows rejects the change, no settings are saved, the switch returns to the
previous Windows registration, and an error keeps the window open. If the
registration cannot be read, saving stops with an error because its effective
state is unknown. A config write failure attempts to restore the previous
Windows enabled/disabled state using the current launch command when enabling.
If that rollback also fails, the error says the requested
Windows choice is still active and asks you to retry saving.

At launch, murmur reconciles both enabled and disabled saved choices. A registry
failure prints a warning and leaves dictation available; the saved choice is
retried on the next launch or Settings save. Background launches may hide that
console warning, so use Settings to retry and see registry errors.

## Diagnostic logs

To troubleshoot background dictation, turn on **Enable diagnostic logging**
under **Data Privacy**, save, and reproduce the problem. Diagnostics include
startup, capture, transcription, fallback and clipboard outcomes.
For per-segment timings, turn on **Include debug details** before reproducing the problem.
Turning off diagnostic logging dims and disables this switch. Murmur remembers
your debug preference for the next time you enable diagnostic logging.
Both options default to off. Debug details apply to the file only.

![Data Privacy with Include debug details disabled while diagnostic logging is off](images/data-privacy.png)

Diagnostics use predefined messages and limited fields such as elapsed time
and error categories. They exclude dictated text, vocabulary contents, audio
and raw exception messages, even with debug details enabled. Diagnostics and
training data are independent. Turning on one leaves the other unchanged.

Choose **Open Logs Folder** to find `%APPDATA%\murmur\logs\murmur.log`.

For microphone problems, look for `Idle microphone callbacks stalled`,
`Microphone capture stalled`, or `Empty capture`. Debug details show whether
Murmur opened or reused the stream. For an empty recording, a positive
`Fully trimmed blocks` count means audio arrived but its timestamps placed it
before the hotkey press. A zero count means no blocks reached that filter.

Murmur keeps the current file and up to four backups of about 1 MB each.
Older logs expire by size, so they can remain indefinitely on a quiet system.
To stop collection and remove existing files, turn off diagnostic logging,
save, then choose **Delete Diagnostic Logs** and confirm. This leaves
training data and usage statistics intact.

## Training-data logging

Logging is disabled by default and enabling it requires confirmation in the
privacy tab. murmur logs only when final text is non-empty and logging is
enabled. The logger runs after the clipboard attempt and writes:

```mermaid
flowchart TB
    Transcript["Non-empty final transcript"] --> Clipboard["Try copying, retry once on failure"]
    Clipboard --> LogDecision{"Training logging enabled?"}
    LogDecision -->|no| Discard["Do not persist audio or transcript"]
    LogDecision -->|yes| Audio["Write mono 16-bit WAV at configured sample rate"]
    Audio --> Metadata["Append one JSON object to transcriptions.jsonl"]
    Metadata --> Done["Keep local training record"]
```

Choose **Open Training Data Folder** in **Data Privacy** to open
`%APPDATA%\murmur\training_data\` in File Explorer. If the folder is missing,
Murmur creates it without enabling training data logging.

```text
training_data/
├── audio/
│   └── YYYYMMDD_HHMMSS_microseconds.wav
└── transcriptions.jsonl
```

Each record holds only what fine-tuning the Ollama cleanup stage needs. Timing
and performance data stay in [local statistics](#local-statistics), joined by
`session_id`:

| Field | Meaning |
| --- | --- |
| `session_id` | The usage statistics session for this dictation, or `null` when statistics are off. |
| `audio_file` | WAV filename in `audio/`. The name also encodes when it was recorded. |
| `cleanup_input` | Text after Whisper and local cleanup, which is the input given to Ollama when it ran. |
| `transcription` | Final text sent to the clipboard. |
| `cleanup_status` | The same Ollama cleanup outcome shown in usage statistics: `success` when Ollama's output was used, `failed` for a request error or rejected output, `skipped` when the input was too long for the model's context, `unavailable` when the cleanup client could not start, or `off` when Ollama cleanup is disabled. Every status except `success` keeps `cleanup_input` as the final text. |
| `cleanup_model` | Model of the Ollama client that handled cleanup, or `null` when no client ran (off or unavailable). A model changed in settings is recorded only after restart, matching when it takes effect. |
| `cleanup_version` | Readable cleanup label, such as `v1`, or `null` when cleanup is off. It is bumped whenever the prompt, examples, output normalization, or acceptance gate changes. |

Rows with `cleanup_status: "success"` form `cleanup_input` to `transcription`
pairs. Other rows keep `cleanup_input` as unlabeled evaluation input. Group or
filter rows by `cleanup_version`; `git log -S 'CLEANUP_VERSION = "v1"'` finds
the code behind a label. A test pins a hash of the built-in prompt and examples
to the current label, so editing the prompt fails until `CLEANUP_VERSION` in
`src/llm_postprocess.py` is bumped. The label does not cover lines from
`user_vocab.json`, so edits to that file do not change it. Older records use an earlier, wider layout
with timing fields and no cleanup fields.

The **Delete Training Data** action displays a file count and approximate size,
asks for confirmation, then removes the logged WAV files and JSONL metadata.
If a dictation is being saved at that moment, deletion waits for it and
removes it too.
Disabling logging stops future writes; it does not delete existing records.

## Local statistics

Statistics collection is enabled by default and stays on this computer. Open
**Settings > Statistics** to view all retained history, refresh it, export CSV,
or delete it. The view highlights how much you have dictated and how long you
wait for text, then charts how sessions ended, where processing time goes, how
each model setup compares, and which problems Murmur ran into or recovered
from. Estimates, such as how long the same words would take to type, are
labelled as estimates.

The database is `%APPDATA%\murmur\statistics.sqlite3`. Worktrees and installed
copies under the same Windows account share it. Normally one instance uses it;
an occasional second instance can write through SQLite's serialized transactions.
Each process owns one background database worker. A database error never blocks
microphone capture or clipboard delivery; a notice flags incomplete history.
Unsaved statistics may be lost. Collection retries on later sessions without a
durable replay queue.

Records include session/run IDs, timestamps, recording duration, final word
count, actual Whisper model and CPU/CUDA device, cleanup model and outcomes,
stage durations/attempt counts, categorized issue codes, recovery outcomes, and
code provenance. They do **not** contain audio, transcript text, prompts,
endpoints, microphone names, or raw error messages. Word count is computed in
memory by splitting the final text on whitespace; it is not an accuracy metric.
Individual audio segment records are not retained.

App version, full Git commit, and whether uncommitted changes were present
identify each run. Source identity is frozen at startup, using the running
package's repository rather than the current shell directory. Restart after
editing or changing commits for useful comparisons. Windows builds embed their
identity during build preparation. Installed wheels report their package version;
their commit and dirty state remain unknown. Any unavailable source or frozen
build identity values also remain unknown rather than being guessed.

**Save** applies a collection toggle to the next session. A session already
collecting finishes normally; enabling does not enroll an active session midway.
Disabling retains existing history. A run that starts with collection disabled
creates no statistics database. Another running instance needs a restart to
observe the saved toggle because configuration is held in each process.
Training-data logging remains independently opt-in. A malformed statistics
boolean repairs to off; whole-file config recovery restores defaults, including
default-on statistics, and displays a repair notice.

History is retained until explicitly deleted. **Delete Session History** asks
for confirmation and clears every session, stage timing, and issue count across
instances. A database generation check rejects old pending writes, so an active
session cannot restore deleted history. It keeps the list of app versions that
have run (one row per launch that recorded a session, with app version, Git commit, and uncommitted-change
flag; no times or session details), training data, and previously exported CSV
files.

A run creates a small lock file in `statistics.sqlite3.runs\` and its run record when it records its first session; launches that never record one leave neither. Unfinished
sessions are marked interrupted on a later launch only when the owning run's
lock establishes that it exited; live or uncertain owners are preserved. A run
deletes its own lock file on clean exit when none of its sessions are
unfinished, and a later launch deletes lock files of exited runs once their
sessions are reconciled.

### Reading the measurements

- Success means non-empty text reached the clipboard on the initial attempt
  or automatic retry. A manual retry leaves that result unchanged. The success rate is
  successes divided by successes plus failures. Cancelled, no-speech,
  interrupted, and active sessions are shown separately and excluded.
- No captured frames without a capture error counts as no-speech. A startup or
  capture error with no usable audio counts as failed.
- Error-recovery fallback rate counts completed transcription attempts that
  entered an alternate transcription route because of an error or unavailable
  component. Empty-live and no-segment routes alone are normal routing counts.
  Cleanup recovery is shown separately. Clipboard success after recovery is
  still a successful session.
- Median and nearest-rank p95 use successful stop-to-clipboard waits. Timing
  begins before recorder stop and live worker draining, ends after clipboard
  delivery, and excludes later training-data logging and overlay feedback.
- Recording length and inference work differ. Live work overlaps recording;
  stage durations must not be added to infer the user's total wait. Failed
  stage durations are reported separately from successful stage averages.
- A stage reads **off** when its feature is disabled, such as Ollama cleanup
  switched off, and **skipped** when it was enabled but not needed, such as
  empty text or text too long for the model's context. Neither counts as a
  failure, and a disabled feature is not recorded as an issue.
- Missing measurements remain unavailable, not zero. Small samples are flagged.
  Model comparisons include recording length and cleanup context; they measure
  observed performance, not transcription accuracy or causal improvement.

CSV export has one row per session, fixed headers, run provenance, and counted
issue codes encoded as deterministic JSON. Each pipeline stage has four
columns: `stage_<name>_outcome`, `stage_<name>_seconds` (total across
attempts), `stage_<name>_attempts`, and `stage_<name>_failed_count`. Durations
are rounded to milliseconds. Missing values become empty cells. Text values that
resemble spreadsheet formulas are escaped in the CSV file only, never in the
database. File formatting/writing occurs outside the database transaction and UI
thread. An empty history export writes no file.

## Vocabulary and network boundary

An optional `user_vocab.json` supplies preferred names and spellings to the
Ollama prompt, as a list of `{"category": ..., "text": ...}` entries rendered
under the prompt's confirmed vocabulary header. See
[Vocabulary Overrides](transcription-and-cleanup.md#vocabulary-overrides) for
the format. Personal vocabulary lives only in this file, not in the built-in
prompt. Source launches use the gitignored file in the repository root. Packaged
launches use `%APPDATA%\murmur\user_vocab.json` so the file remains writable and
survives replacement of the application folder. Murmur only reads the file;
edit it by hand. It is loaded lazily only when
the Ollama post-processor is built; it does not change Whisper's recognition and
is ignored when Ollama cleanup is disabled.

Whisper audio inference and the default Ollama endpoint are local. If
`ollama_endpoint` points to another machine, the final transcript sent for
cleanup leaves the local computer. The Ollama cleanup result is accepted only
when it remains transcript-like; otherwise murmur keeps the locally cleaned
text.

Installed copies contact GitHub only when **Check for updates** is clicked. The
request names this repository's public releases and carries no token, settings,
statistics, audio, or transcript data. See
[Updates](getting-started.md#updates).

## Source map

- [`src/settings_gui.py`](https://github.com/laceyp99/murmur/blob/main/src/settings_gui.py): UI thread, validation, save,
  connection test, and deletion workflow.
- [`src/statistics_view.py`](https://github.com/laceyp99/murmur/blob/main/src/statistics_view.py): Statistics tab
  values, charts, and CSV export.
- [`src/recording_overlay.py`](https://github.com/laceyp99/murmur/blob/main/src/recording_overlay.py): recording
  overlay states, timers, and window.
- [`src/settings_schema.py`](https://github.com/laceyp99/murmur/blob/main/src/settings_schema.py): tabs, defaults,
  bounds, and restart metadata.
- [`src/config.py`](https://github.com/laceyp99/murmur/blob/main/src/config.py): config path, defaults, recovery, and
  atomic persistence.
- [`src/logger.py`](https://github.com/laceyp99/murmur/blob/main/src/logger.py): opt-in WAV/JSONL storage and purge.
- [`src/user_vocab.py`](https://github.com/laceyp99/murmur/blob/main/src/user_vocab.py): vocabulary file handling.
