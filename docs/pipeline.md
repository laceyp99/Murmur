# Pipeline Overview

murmur has one user-visible workflow: press the hotkey, speak, press the hotkey
again, and paste the final transcript. Internally, that workflow is split into a
live path and a fallback path.

The live path starts VAD segmentation and Whisper transcription while recording
is still active. This lowers stop-time latency because many sealed speech
segments have already been transcribed before the user presses the hotkey to stop recording.

The fallback path keeps the system reliable. murmur still records the full audio
clip, so if live VAD or live transcription degrades—or produces no usable text—
finalization can recompute the transcript from the full recording.

```mermaid
flowchart LR
    HotkeyStart["Start hotkey"] --> HotkeyFilter["Suppress chord repeats and release"]
    HotkeyFilter --> AppStart["MurmurApp._on_recording_start"]
    AppStart --> StartAllowed{"Startup still allowed?"}
    StartAllowed -->|yes| InputCheck{"Closed or missing saved input<br/>and Windows input count increased?"}
    InputCheck -->|yes| Rescan["Refresh input list"]
    Rescan --> InputResolver["Resolve preferred or default microphone"]
    InputCheck -->|no| InputResolver
    StartAllowed -->|no| PendingDiscard["Close any opened stream,<br/>cancel workers and restore playback"]
    InputResolver --> Recorder["AudioRecorder starts capture"]
    Refresh["Settings Refresh or stopped input"] --> DeferredRefresh["Refresh PortAudio after stream closes"]
    DeferredRefresh --> InputResolver
    Idle["Keep microphone ready"] --> Monitor{"Disconnected or no blocks for 3 s?"}
    Monitor -->|yes| Reopen["Refresh and reopen in background"]
    Reopen -->|blocks arrive| Idle
    Idle -->|fallback idle and Windows input count increases| Reopen
    Reopen -->|open fails or no first block| OnDemand["Open on next hotkey"]
    OnDemand --> InputCheck
    Recorder --> CaptureCommit{"Commit capture before cancellation?"}
    CaptureCommit -->|yes| OverlayRecording["Show timer and loudness bars"]
    OverlayRecording --> LiveWorker["Start live transcription worker"]
    LiveWorker --> LiveVad["Start live VAD worker;<br/>replay buffered opening audio in order"]
    LiveVad --> MediaPause["Optional media check and pause<br/>on a separate thread"]
    CaptureCommit -->|no| PendingDiscard
    SecondPress["Second press during preparation"] --> PendingCancel["Mark pending start cancelled"]
    PendingCancel -.-> StartAllowed
    PendingCancel -.-> CaptureCommit
    PendingDiscard --> Cancelled
    Exit["Exit, Ctrl+C, or application error"] --> DeliveryClaimed{"Delivery already claimed?"}
    OverlayRecording --> Cancel["Pill X or tray Cancel dictation"]
    OverlayProcessing --> Cancel
    OverlayCleaning --> Cancel
    Cancel --> DeliveryClaimed
    DeliveryClaimed -->|yes| FinishClaimed["Allow claimed copy and saving;<br/>quit if Exit"]
    DeliveryClaimed -->|no| Discard["Stop capture, restore owned playback,<br/>discard queued work and suppress output"]
    Discard --> Cancelled["Ignore active call results;<br/>Ready after cancel or quit after Exit"]

    Recorder --> Blocks["100 ms float32 audio blocks"]
    Blocks --> FullBuffer["Full recording buffer"]
    Blocks --> LiveVad
    Recorder --> Overflow["Input overflow: keep recording,<br/>latch capture-integrity warning"]
    Overflow -.-> Notify
    Overflow -.-> OverlayResult

    LiveVad --> Frames["20 ms VAD frames"]
    Frames --> SpeechSegments["Sealed live speech segments"]
    SpeechSegments --> LivePrepare["Resample to 16 kHz<br/>low-pass before downsampling + normalize"]
    LivePrepare --> LiveWhisper["Serial live Whisper transcription"]
    LiveWhisper --> Accumulator["TranscriptAccumulator"]

    HotkeyStop["Second press after capture starts"] --> AppStop["MurmurApp._on_recording_stop"]
    AppStop --> StopRecorder["Stop recorder and return AudioData"]
    StopRecorder --> OverlayProcessing["Show spinner and Transcribing"]
    StopRecorder --> StopLive["Stop and drain live workers"]
    StopLive --> LiveDecision{"Live path healthy and non-empty?"}
    Accumulator --> LiveDecision
    LiveDecision -->|yes| LiveCleanup["finalize_segment_texts<br/>boundary join + local + optional Ollama"]
    LiveDecision -->|no or degraded| Offline["Fallback from full AudioData"]
    FullBuffer --> Offline
    Offline --> OfflineVad{"Offline VAD available and finds speech?"}
    OfflineVad -->|yes| OfflinePrepare["Resample segments to 16 kHz<br/>low-pass before downsampling + normalize"]
    OfflinePrepare --> OfflineWhisper["Whisper segment transcription"]
    OfflineVad -->|no| FullPrepare["Resample full clip to 16 kHz<br/>low-pass before downsampling + normalize"]
    FullPrepare --> FullClip["Whisper full clip"]
    OfflineWhisper --> OfflineCleanup["transcribe_segments<br/>Whisper + join + cleanup"]
    FullClip --> OfflineCleanup
    LiveCleanup -.->|Ollama request starts| OverlayCleaning["Show spinner and Cleaning up"]
    OfflineCleanup -.->|Ollama request starts| OverlayCleaning

    LiveCleanup --> ClaimDelivery{"Claim delivery before cancellation?"}
    OfflineCleanup --> ClaimDelivery
    ClaimDelivery -->|yes| Clipboard["Copy final text, retry once on failure"]
    ClaimDelivery -->|no| Discard
    Clipboard --> Notify["Report result and timing"]
    Notify --> Diagnostics["Console and optional rotating diagnostics"]
    Clipboard --> Training["Optional training data after copy attempt"]
    Clipboard --> OverlayResult["Show copy result or retry controls"]
    AppStart -.-> Stats["Content free session statistics"]
    Clipboard -.-> Stats
    Stats --> StatsQueue["Bounded background SQLite writer"]
```

## Main Concepts

Local usage statistics observe the session lifecycle without owning dictation.
The session collector records numeric metadata, major stage outcomes, routes,
and fixed issue codes. Source text/audio never enter its snapshots. Clipboard
success finalizes the record before training-data logging, and cancellation
uses the existing delivery claim so late work cannot overwrite the outcome.
Live inference observations are aggregated per session rather than retained as
segment history. See [Local statistics](settings-and-privacy.md#local-statistics)
for retention, controls, code provenance, and measurement definitions.

### Hotkey

Press the configured hotkey once to start recording. Once capture starts, press
it again to stop and finalize the dictation for clipboard output. The default
hotkey is `Ctrl+Shift+Space`.

For a single-chord hotkey such as `Ctrl+Shift+Space`, Murmur consumes repeat
presses and the release of the activation key, including when modifiers are
released first. This prevents a focused media control from receiving a stray
Space release. Only the fresh key press that completes the chord is consumed.
Keys pressed before the chord matched keep their repeats and release, so holding
Space first and then adding modifiers does not trigger recording on auto-repeat
or leave the focused application treating Space as held. Unmatched key presses
pass through normally. Sequence hotkeys retain the keyboard library's event
handling.

If the second press arrives during preparation, it cancels the pending recording
instead. The request preserves cancellation even if the startup callback has not
run yet. A cancelled start produces no dictation output or recording pill. See
[Cancellation](#cancellation) for startup cleanup and playback restoration.

### Audio capture

`AudioRecorder` opens a `sounddevice.InputStream` at the configured sample rate,
mono channel, and `float32` sample format. The stream callback stores each block
in the full recording buffer and forwards a copy to the live VAD worker when the
live callback is active.

Capture starts before live worker setup and optional media handling. Live VAD
receives buffered opening blocks before fresh audio. Worker setup failures use
the full recording for offline finalization.

By default the microphone opens on the hotkey and closes after each session.
With **Keep microphone ready**, the stream opens at startup, before hotkey
registration, and idle callbacks are dropped without copying. The hotkey then
records from the running stream, trimming the first block to the activation
time when the driver reports timestamps. Stop keeps a healthy stream open; Exit
closes it before model teardown.

With **Keep microphone ready**, the background monitor checks about every
300 ms. It refreshes and reopens a disconnected idle stream or one that has
delivered no blocks for three seconds, even if the driver reports it as active.
Murmur tries one background reopen. If it fails or the replacement stalls
again before delivering blocks for three seconds, Murmur opens on demand.
Once input lasts three seconds or a dictation captures audio, the monitor
can recover from a later stall. The hotkey also checks for stale
input in case it arrives before the next monitor check. It can wait for a
driver reset in progress, but background recovery releases the recording lock
before waiting for audio.

When the selected device is missing, the idle fallback monitor compares the
live Windows input count with the count at PortAudio initialization. An increase
triggers a background refresh and the usual name and host API match. An
unrelated input cannot replace the saved preference. A recording that starts
during the check keeps its input until stop.

After a mid-recording disconnect, the stream closes and there is no idle
monitor. Before opening a stream or reusing a fallback for a missing saved
input, Murmur also checks for an increased Windows input count. This lets
the first hotkey refresh the list before choosing a microphone if the device
returned while the stream was closed or between monitor checks. A healthy
ready stream on the selected microphone skips this check.

During recording, three seconds without a block entering the recording buffer
triggers the same recovery as a disconnect. Silent samples count as progress.
Stopping with an empty buffer also requests a refresh before the next recording.

At stream start, the shared input resolver tries the saved microphone, then the
current Windows default if the preferred input is missing or cannot open. It
keeps the saved preference during fallback. A device choice made during a
recording applies to the next recording. If the stream stops unexpectedly,
Murmur ends capture and attempts to finalize audio already in the full buffer.
It then refreshes PortAudio's device list. Settings Refresh also refreshes the
backend, but waits for an active stream to close before doing so. An idle
ready stream closes on Refresh and reopens at the next recording.
Stream status queries share the backend lock with stream closure and refresh.
A failed status query ends capture through the same audio-preserving error path
as an unexpected stream stop. Capture-error and duration-limit callbacks are
bound to the session that registered them, so a delayed error cannot finalize
a newer recording.

Input overflow is handled separately from a stopped stream. The callback latches
an `input_overflowed` flag for the current recording and continues storing and
forwarding delivered audio blocks. Stop includes the flag in `AudioData`, so it
survives both live and offline finalization. Repeated overflows produce one
content-safe console warning at finalization. The flag resets on the next
recording, and idle callbacks do not set it.

Overflow means PortAudio already lost some input samples. Offline fallback
cannot recover those samples, so overflow alone does not force retranscription.
If copying succeeds, Murmur replaces ordinary success feedback with an
incomplete-audio warning. Captured audio and clipboard text are preserved;
warning text is never added to the transcript.

The current recorder block size is 100 ms:

```python
blocksize = int(self.sample_rate * 0.1)
```

That block size is large enough to keep capture overhead low, while the VAD
worker later reframes the audio into smaller WebRTC-compatible frames.

### Media pause and resume

When media pause is enabled, Murmur checks and pauses playback on a separate
thread after capture and live worker setup. The beginning of the recording can
therefore include background playback. A stop or cancellation skips a pause
that has not begun. Teardown closes the microphone before waiting for an
in-flight media operation, then resumes playback only if its pause request
succeeded. This also restores a successful pause that finishes after Stop.
After a hotkey stop, resume runs on its own thread beside transcription and
cleanup, so a slow media call does not delay the clipboard. The session still
waits for resume to finish before a new recording can start.

Pause targets the current Windows media session and remembers that session's
source app. Resume plays only a session from that same app, preferring one that
reports paused and then the current session. Status only ranks matches, because
an app may not report paused yet when Stop follows the pause closely. If another
app became current during dictation, it is left alone. If the paused app closed,
Murmur clears ownership without starting anything.

Playback ownership is consumed once, so overlapping teardown does not resume
twice. A failed pause request does not schedule a resume, and a resume failure
does not prevent capture and worker cleanup. Sessions are matched by app, not by
tab, so a browser with several paused tabs may resume a sibling tab.

Each media call waits up to 2 seconds on one shared background thread. On
timeout Murmur stops waiting for the call. Windows does not cancel the
underlying request, so a timed-out pause or resume may still take effect later
without reporting success to Murmur. The media thread never keeps Murmur
running after exit.

### Live Segmentation

`LiveVADSegmentationWorker` receives recorder blocks through a queue. It splits
them into fixed-duration frames, runs WebRTC VAD, tracks speech and silence, and
emits complete `LiveSpeechSegment` objects only when speech has been sealed by
enough trailing silence.

### Live Transcription

`LiveTranscriptionWorker` receives sealed speech segments and transcribes them
serially. It does not apply document-level cleanup per segment. Instead, it
stores ordered `TranscriptChunk` objects in `TranscriptAccumulator`, preserving
segment order by `segment_id`.

All transcription paths use each clip or segment's source sample rate to
resample to Whisper's 16 kHz rate before amplitude normalization and inference.
`Transcriber` reuses `vad_audio.resample_audio()` for this conversion and skips
resampling for 16 kHz input. The original waveform and segment timing metadata
remain at the recording rate, preserving the full recording for fallback.

Recording defaults to 16 kHz and accepts configured rates from 8 to 96 kHz when
the input device accepts them. Live VAD supports 8, 16, 32, and 48 kHz; other
rates use the offline fallback. Higher recording rates use larger buffers and
require conversion before inference. When downsampling, the shared resampler
evaluates a centered NumPy windowed-sinc low-pass filter directly at each output
position. This reduces high-frequency noise folding into Whisper's speech band
without shifting segment timing. It keeps speech through 6 kHz within 0.1 dB at
every supported rate, including 22.05 and 24 kHz. Short clips use endpoint
padding; upsampling retains linear interpolation.

Peak normalization then scales each clip to full scale.

### Finalization

When recording stops, murmur stops capture, flushes pending VAD state, drains
queued live transcription work, and first checks the per-recording degraded flag.
If the live path is healthy and its accumulator contains text,
`finalize_segment_texts()` joins the ordered chunks and performs the final
cleanup pass.

If the live path degraded or produced no text, murmur falls back to the full
recorded clip. The fallback path runs offline VAD segmentation and then Whisper
transcription over the resulting speech segments. If offline VAD is unavailable
or finds no speech, murmur transcribes the full clip directly. Both the segmented
fallback and full-clip path perform final cleanup through
`transcribe_segments()`; a completed recording receives one final cleanup path,
not one cleanup call per live chunk.

The recorder's full buffer is held in memory until finalization. It is not saved
to disk unless opt-in training-data logging is enabled and non-empty final text
is produced.

### Recording overlay

A small dark pill above the primary display's taskbar mirrors each session.
It never shows transcript text or takes focus. Buttons show a circular
highlight on hover. Clicks outside the rounded pill pass through.

While recording, the pill reads microphone loudness to draw about the last two
seconds as scrolling bars, one per 100 ms of audio with the newest on the right.
Silence is a row of dots. Loudness is computed locally from the recording
already in memory, and is never logged, saved, or sent anywhere. If it cannot be
read, the pill shows dots and recording continues.

A timer left of the bars shows the recording time as `m:ss`. In the last 15
seconds before `max_recording_duration`, it becomes an amber countdown (`15s`
down to `1s`). The pill keeps one width for the whole recording.

| Session moment | Overlay |
| --- | --- |
| Preparing, or preparation cancelled before capture commits | No recording pill |
| Capture started and committed before cancellation | Recording timer, scrolling loudness bars, and X |
| Capture stopped by hotkey or maximum duration | Loading spinner, `Transcribing`, and X |
| Optional Ollama cleanup request starts | Same pill with `Cleaning up`; skipped when cleanup is off or unavailable |
| User cancels before delivery | `Cancelled`, visible until workers finish and for at least 1 second |
| Exit | Overlay closes; no late recording or result feedback |
| Final text copied to the clipboard | Checkmark and `Copied to clipboard`, hidden after about 2 seconds |
| Final text copied after input overflow | Warning symbol and `Copied; some audio lost`, hidden after about 3 seconds |
| Both clipboard attempts failed | Amber `Couldn't copy` with a clockwise arrow (**Retry copy**) and **X** (**Discard transcription**) |
| Start failure, no audio, no speech, or transcription failure | Warning symbol and a fixed short message, hidden after about 3 seconds |

The [failed copy](troubleshooting.md#clipboard-copy-failed) stays on screen for
up to 15 seconds, with a warning in the final 5 seconds. Starting a new
dictation discards the pending text and clears the recovery pill.

The recording bars appear only after `AudioRecorder` has started the input
stream and startup commits before cancellation; a failed start shows the error
instead. A cancelled preparation stays quiet. Requests carry a session number
so a late event from an earlier session cannot hide or replace a newer one.

Capture commits before the pill request is queued to the UI thread. The
microphone can therefore begin capturing before the pill is visible. A second
hotkey press in that gap follows normal stop-and-finalize behavior.

The overlay is drawn on the same persistent CustomTkinter UI thread as the
settings window, and `MurmurApp` only queues requests to it. Any overlay failure
is contained there and logged once without content, so capture, fallback,
cleanup, and clipboard output continue unchanged. Optional media pause/resume
warnings go to diagnostics and stay off the overlay. If the UI thread itself
cannot start, the tray menu status reads `Settings unavailable`.

A successful copy shows a green check. When the copy has a caveat, the pill names
the most important one: a microphone that disconnected mid-recording, then the
recording-length limit, then input overflow, then a failed or unavailable Ollama
cleanup. Warnings also reach the console and any enabled diagnostic file.
Failure and cancellation feedback takes precedence over these copied caveats.

### Cancellation

Pressing the hotkey again during preparation discards the pending start. After
capture starts, that hotkey stops and finalizes the recording normally. To
discard dictation during recording or processing, including optional Ollama
cleanup, use the pill's **X** or the tray's **Cancel dictation** action. The tray
action also works if the overlay is unavailable.

Choosing **Exit** blocks new recordings, requests cancellation of the current
session, and closes the overlay before waiting for shutdown. Media successfully
paused by the session resumes before teardown waits for active model calls.

The foreground entrypoint also runs shutdown when the tray loop returns, Ctrl+C
interrupts it, or startup or the tray loop raises an error after app construction
completes. Failed construction does not attempt shutdown on a partial instance.

On Windows, the tray message loop runs in a managed worker thread. The main
thread checks for tray completion every 100 ms so console Ctrl+C can initiate
shutdown without waiting for a tray interaction. Shutdown restores owned
playback, stops the tray, and joins its worker. A stop requested before the tray
is ready is retained and applied when startup completes. Other platforms keep
the tray loop on the main thread to respect their backend requirements.

#### Output delivery boundary

Cancellation and delivery atomically claim the session. If cancellation claims
it first, the existing clipboard is left untouched and no training-data entry
is saved. If delivery has already claimed it, the claimed clipboard and optional
logging operation can finish, including during Exit.

#### Pending startup cleanup

A cancelled request survives even if the startup callback has not run yet.
Cancellation before stream opening returns to Ready without opening the
microphone or showing a recording pill. If stream opening was already underway,
the call may have to return; Murmur closes any resulting stream and discards
its audio without recording feedback. Exit also blocks startup callbacks that have not
begun yet and completes shutdown instead of returning to Ready.

#### Recording and processing cleanup

When cancellation wins the delivery claim, it stops capture, drops queued live
work, skips remaining processing and fallback stages, and suppresses clipboard
output and opt-in training-data saving. Partial text is not delivered.

Whisper and Ollama calls already running may finish safely, but their results
are ignored. The pill immediately shows `Cancelled`; new recordings remain
blocked until workers and any active call finish. Audio and accumulated text
are then released, and the app returns to Ready. Feedback remains visible for
at least one second, unless a new recording replaces it. Exit keeps the overlay
closed and completes shutdown instead. Active calls are not forcibly terminated,
so they can delay process exit.

## Implementation Map

| Stage | Primary code | Notes |
| --- | --- | --- |
| Hotkey orchestration | [`src/main.py`](https://github.com/laceyp99/murmur/blob/main/src/main.py) | Starts and stops capture, workers, finalization, and fallback. |
| Audio capture | [`src/audio.py`](https://github.com/laceyp99/murmur/blob/main/src/audio.py) | Owns stream callback, full audio buffer, max duration stop. |
| Live VAD | [`src/vad_live.py`](https://github.com/laceyp99/murmur/blob/main/src/vad_live.py) | Converts blocks into frames and emits sealed speech segments. |
| Offline VAD | [`src/vad_segmenter.py`](https://github.com/laceyp99/murmur/blob/main/src/vad_segmenter.py) | Segments full clips during fallback or non-live processing. |
| Live transcription | [`src/transcription_live.py`](https://github.com/laceyp99/murmur/blob/main/src/transcription_live.py) | Serial queue, retry, ordered accumulation, metrics. |
| Whisper transcription | [`src/transcription.py`](https://github.com/laceyp99/murmur/blob/main/src/transcription.py) | Loads Whisper, resamples and normalizes audio, transcribes segments. |
| LLM cleanup | [`src/llm_postprocess.py`](https://github.com/laceyp99/murmur/blob/main/src/llm_postprocess.py) | Optional Ollama pass with conservative acceptance checks. |
| Delivery and persistence | [`src/main.py`](https://github.com/laceyp99/murmur/blob/main/src/main.py) | Copies text, reports the result, and invokes opt-in logging. |
| Recording overlay | [`src/recording_overlay.py`](https://github.com/laceyp99/murmur/blob/main/src/recording_overlay.py) | Status pill with loudness bars, cancellation, and copy recovery. State requests are queued through `src/settings_gui.py`. |
