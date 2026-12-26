# Troubleshooting

## Common issues

### Failed to register hotkey

Open **Settings** from the tray. If a temporary shortcut is listed, you can
use it immediately. Click **Save** to retry your preferred shortcut or
change **Hotkey** on the General tab and save. See
[shortcut recovery](settings-and-privacy.md#shortcut-recovery) for the banner messages.

### No speech detected

- Check the microphone shown in **Settings > General**. Use **Refresh** after
  connecting a device, or choose **System default** to follow Windows.
- Click **Test microphone** and speak. If the meter stays empty, check the
  device's mute switch, its input volume, and Windows microphone privacy
  settings. If it barely moves, move closer or raise the input volume until
  speech reaches the yellow.
- After a preferred microphone disconnects, check **Using** or **Will use** in
  Settings before the next recording. A fallback input can open successfully but
  detect no speech if you keep speaking into the disconnected microphone.
- Confirm that the microphone works and that Windows has a usable default input
  when Murmur needs to fall back.
- Check microphone permissions in Windows Settings.
- Speak long enough for a VAD segment to close; silence closes a segment but
  does not stop the overall recording.

### Clipboard copy failed

If the amber pill says **Couldn't copy**, Murmur has already retried once.
Click the clockwise arrow (**Retry copy**) on the pill to try once more.
While Windows is copying,
Murmur ignores additional retry and discard clicks. After a successful copy, paste with
`Ctrl+V`. To give up the saved retry, click **X** (**Discard transcription**).

You have 15 seconds to retry. The pill warns you with 5 seconds left.
If a retry fails during that warning, **Retry failed** replaces **Expires soon**.
Retrying does not restart the timer.
A retry started before expiry finishes and shows a checkmark on success.
If that last attempt fails after expiry, the pill closes.
**Retry before starting another dictation.**
Starting a new dictation, exiting Murmur or successfully copying the text
ends recovery immediately.

If you enabled training data logging, a successful log write keeps a separate
local copy even after you discard the retry.

### There is a short pause after stopping

murmur transcribes completed speech segments during recording, but it still
performs a final flush, transcript cleanup, and optional Ollama request after
the stop hotkey. The remaining delay is usually the last queued segment and
those finalization steps. Lower `vad_silence_duration_ms` carefully if segments
are taking too long to close.

### Ollama warmup or cleanup failed

- Confirm Ollama is running at the configured `ollama_endpoint`.
- Open **Settings > LLM Cleanup** and look for a warning under **Ollama model**.
  It says if you need to pick an installed model or one that can generate text.
- Increase `ollama_timeout_seconds` if long dictations come back without
  cleanup. Turn on **Preload Ollama model** so model loading happens during
  recording rather than inside this limit. Connecting during dictation is
  capped at 5 seconds regardless.
- After a failed connection, murmur skips Ollama for 30 seconds and the overlay
  reads "Copied without cleanup."
- murmur falls back to the locally cleaned transcript when Ollama is unavailable.

### Slow transcription

- Use a smaller Whisper model such as `tiny` or `base`.
- If you installed a release build, transcription runs on the CPU, even with an
  NVIDIA GPU. To use the GPU, make a
  [local GPU build](getting-started.md#local-gpu-build).
- To confirm GPU use in a source run or local GPU build, check the console at
  startup for `Transcription device device=cuda`. Without a console, turn on
  [diagnostic logs](settings-and-privacy.md#diagnostic-logs), restart murmur,
  and look for the same text in `murmur.log`. If a source run shows
  `device=cpu`, check the [CUDA setup](getting-started.md#install-from-source).

## Diagnose packaged model loading (maintainers)

Use this check when a packaged release exits before the tray appears and
you suspect model downloading or loading. Run it from the repository root
after [building the executable](getting-started.md#build-a-packaged-release).

The regular build self-check stays offline and does not test model downloads.
This check downloads and loads Whisper's `tiny` model on CPU in a fresh
temporary cache, so an already-cached model cannot hide a download failure.
It requires internet access and leaves your usual cache and settings alone.

```powershell
$modelCheckDir = Join-Path $env:TEMP ("murmur-model-check-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $modelCheckDir | Out-Null
$previousModelCache = $env:MURMUR_PACKAGING_SELF_CHECK_MODEL_CACHE
$previousCheckLog = $env:MURMUR_PACKAGING_SELF_CHECK_LOG
try {
    $env:MURMUR_PACKAGING_SELF_CHECK_MODEL_CACHE = Join-Path $modelCheckDir "models"
    $env:MURMUR_PACKAGING_SELF_CHECK_LOG = Join-Path $modelCheckDir "error.txt"
    $check = Start-Process -FilePath .\dist\murmur\murmur.exe `
        -ArgumentList "--packaging-self-check" -WindowStyle Hidden -Wait -PassThru
    if ($check.ExitCode -ne 0) {
        throw "Model check failed. Inspect $modelCheckDir\error.txt"
    }
    Write-Host "Model download and loading passed. Temporary files: $modelCheckDir"
}
finally {
    $env:MURMUR_PACKAGING_SELF_CHECK_MODEL_CACHE = $previousModelCache
    $env:MURMUR_PACKAGING_SELF_CHECK_LOG = $previousCheckLog
}
```

A successful result confirms that the packaged app can download and load
a model. It does not test the microphone, tray, clipboard, autostart, or
CUDA. If it fails, use `error.txt` in the printed temporary directory to
investigate; if that file is absent, the process may have failed before
Python could capture the error. The temporary directory can be deleted
afterward.

## Failure and fallback behavior

For implementation details and the full fallback ladder, see
[Fallbacks and Failure Modes](failure-and-fallbacks.md). murmur keeps the full
recording in memory, so live VAD or live transcription failures generally
degrade to offline processing instead of losing the recording.
