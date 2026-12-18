# Fallbacks And Failure Modes

murmur treats the live pipeline as an optimization, not the only source of
truth. The full recording remains available until finalization, so most live
failures degrade to a slower full-recording path instead of losing the user's
dictation. A recording with no captured audio or a final transcription exception
is reported as a failure and does not produce clipboard output.

Explicit cancellation, including cancellation requested by **Exit**, deliberately
discards unfinished dictation instead of triggering offline fallback. When
cancellation wins the delivery claim, it prevents clipboard output and
training-data saving. If delivery already claimed the session, its operation
may complete while the app exits. Pipeline failure still preserves audio for
fallback; intentional discard does not. See
[Cancellation](pipeline.md#cancellation) for startup, playback, overlay, and
shutdown details.

## Fallback Overview

```mermaid
flowchart TB
    Recording["Recording active"] --> FullBuffer["Full audio buffer is always kept"]
    Recording --> LivePath["Live VAD and live Whisper path"]

    LivePath --> LiveStatus{"Live path healthy?"}
    LiveStatus -->|yes| LiveText["Use accumulated live transcript"]
    LiveStatus -->|no| Degraded["Mark live pipeline degraded"]

    Stop["Stop hotkey or max duration"] --> Finalize["_finalize_recording"]
    FullBuffer --> Finalize
    LiveText --> Finalize
    Degraded --> Finalize

    Finalize --> Decision{"Use live text?"}
    Decision -->|yes| LiveCleanup["Finalize ordered live chunks"]
    Decision -->|no| Recompute["Recompute from full recording"]
    Recompute --> OfflineVad{"Offline VAD available and finds speech?"}
    OfflineVad -->|yes| Segments["Transcribe VAD segments"]
    OfflineVad -->|no| FullClip["Transcribe full clip"]
    Segments --> OfflineCleanup["Join and finalize text"]
    FullClip --> OfflineCleanup
    LiveCleanup --> Clipboard["Copy to clipboard"]
    OfflineCleanup --> Clipboard
```

## Live Degradation Sources

```mermaid
flowchart LR
    Callback["Recorder block callback failure"] --> Degraded["live_pipeline_degraded"]
    VadInit["Live VAD init failure"] --> Disabled["live VAD disabled"]
    VadWorker["Live VAD worker exception"] --> Degraded
    VadCallback["Live segment callback failure"] --> Degraded
    WhisperFail["Live Whisper segment failure after retry"] --> Degraded
    StopCheck["Worker degraded during stop"] --> Degraded

    Degraded --> FullFallback["Fallback to full recording at finalization"]
    Disabled --> FullFallback
```

A degraded live path does not mean the recording failed. It means murmur should
ignore partial live output and rebuild the final transcript from the full
recording. Live VAD initialization failure is handled as a disabled optimization
and leads to the same fallback when no live text is available.

## Offline Fallback Ladder

When the live transcript cannot be used, `_process_audio()` calls
`_transcribe_audio()`:

```mermaid
flowchart TB
    AudioData["AudioData from recorder"] --> Segmenter{"Get WebRTCVADSegmenter"}
    Segmenter -->|unavailable| FullClip["Whisper full clip"]
    Segmenter -->|available| SegmentAudio["segment_audio(audio)"]
    SegmentAudio -->|raises| FullClip
    SegmentAudio -->|no segments| FullClip
    SegmentAudio -->|segments| TranscribeSegments["Whisper each segment serially"]
    TranscribeSegments --> FinalText["Final cleaned text"]
    FullClip --> FinalText
```

Both `transcribe_segments()` and `transcribe()` perform the local document
cleanup and optional Ollama pass before returning. This gives murmur three
chances to produce useful text:

1. Use the live transcript accumulated during recording.
2. Recompute from offline VAD speech segments.
3. Transcribe the full clip if VAD is unavailable or unhelpful.

## Clipboard And Logging Outcomes

If the first copy fails, Murmur waits 100 ms and tries once more. On Windows,
the clipboard library can also wait during each attempt. If both attempts
fail, Murmur offers [manual recovery](troubleshooting.md#clipboard-copy-failed)
and reports the failure without transcript text in diagnostics.

Statistics and opt-in training data logging use the outcome after automatic
delivery. A manual retry only attempts to copy the saved text. It does not
change statistics or save another training example.

```mermaid
flowchart TD
    FinalText["Non-empty final transcript replaces any pending retry"] --> Clipboard{"Copy succeeds?"}
    Clipboard -->|no| Retry{"Retry after 100 ms succeeds?"}
    Clipboard -->|yes| Copied["Show copied"]
    Retry -->|yes| Copied
    Retry -->|no| Failed["Offer retry for up to five minutes"]
    Failed -->|each click| Manual{"Copy succeeds?"}
    Manual -->|yes| Clear["Clear pending text"]
    Manual -->|no| Keep["Keep original expiry"]
    Failed -->|discard, expiry, exit or next delivery| Clear
    Copied --> Outcome["Record automatic delivery outcome"]
    Failed --> Outcome
    Outcome --> Logging{"Training data logging enabled?"}
    Outcome -.-> Stats["Content free delivery outcome"]
    Stats --> Worker["Optional statistics worker"]
    Logging -->|yes| SaveLog["Save WAV and JSONL metadata"]
    Logging -->|no| SkipLog["Do not persist transcript or audio"]
```

## Content Safety In Logs

Statistics storage failures are contained independently of transcription and
clipboard delivery. Locked, incompatible, or unavailable SQLite storage leaves
dictation running, flags incomplete history, and allows a later session to
retry collection. It never persists transcript/audio as a recovery mechanism.
A final session snapshot that encounters a SQLite lock is retried once after
0.5 seconds on the background worker. Intermediate snapshots and other storage
errors are not retried this way. Persistent failure still flags incomplete
history; neither the wait nor the retry blocks dictation or clipboard delivery.
CSV export and Settings reads also use the statistics worker, with file writing
outside its database transaction.

An optional cleanup timeout or rejected result can return the local transcript
and still produce a successful clipboard delivery. Typed observations at the
cleanup source preserve that recovered failure; comparing returned strings
cannot identify it. Normal empty-live/no-segment routing is reported separately
from error-driven recovery. Failed microphone startup or unrecoverable capture
counts as a failed session; a no-frame stop without a capture error is no-speech.
Abruptly abandoned sessions are interrupted, while intentional cancellation is
cancelled. These outcomes follow the existing session and delivery ownership.

The live path reports segment counts and latency summaries. Opt-in debug
details include per-segment timings and IDs. Both levels exclude transcript
text, vocabulary and raw exception details. See
[Diagnostic logs](settings-and-privacy.md#diagnostic-logs) for storage and deletion.

## Implementation Map

| Failure or fallback | Code |
| --- | --- |
| Live pipeline degraded flag | [`src/main.py`](https://github.com/laceyp99/murmur/blob/main/src/main.py) |
| Live block callback error handling | [`src/audio.py`](https://github.com/laceyp99/murmur/blob/main/src/audio.py) and [`src/main.py`](https://github.com/laceyp99/murmur/blob/main/src/main.py) |
| Live VAD worker degradation | [`src/vad_live.py`](https://github.com/laceyp99/murmur/blob/main/src/vad_live.py) |
| Live transcription retry and degradation | [`src/transcription_live.py`](https://github.com/laceyp99/murmur/blob/main/src/transcription_live.py) |
| Full recording fallback | [`src/main.py`](https://github.com/laceyp99/murmur/blob/main/src/main.py) |
| Offline VAD fallback to full clip | [`src/main.py`](https://github.com/laceyp99/murmur/blob/main/src/main.py) |
| Clipboard result handling | [`src/main.py`](https://github.com/laceyp99/murmur/blob/main/src/main.py) and [`src/clipboard.py`](https://github.com/laceyp99/murmur/blob/main/src/clipboard.py) |
| Optional training data logging | [`src/logger.py`](https://github.com/laceyp99/murmur/blob/main/src/logger.py) |
