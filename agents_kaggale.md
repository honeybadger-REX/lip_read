# Kaggle and pipeline map for agents

Read this before changing the Kaggle, Google Drive, preprocessing, or export paths. Keep this map and README.md aligned with the code.

## One-video flow

```mermaid
flowchart TD
  N[Notebook quick-start cell] --> W[kaggle/run.py wrapper]
  W --> K[kaggle_drive_run.py]
  K --> S[Kaggle Secret: GDRIVE_TOKEN_JSON]
  K -->|rclone download| D[Google Drive source folder]
  K --> V[Videos in Kaggle scratch]
  K --> P[lip_pipeline.py --preprocess]
  P --> R[lip_run.py orchestration]
  R --> A[lip_audio.py: extract audio]
  A --> ASR[Whisper: word transcript]
  ASR --> MFA[MFA: refine word times]
  MFA --> Q[lip_preprocess.py: choose safe word boundaries]
  Q --> T[worker parts: TalkNet + MediaPipe]
  T --> E[lip_export.py: NPY frames + CSV]
  E --> O[Local preprocessed output]
  O -->|completed video + marker, then CSVs| B[Google Drive destination/preprocessed]
  K -->|successful run only: remove scratch| X[Kaggle scratch files]
```

The current Kaggle runner does not set fixed transcription windows, so Whisper/MFA align the full video first. Then parts are split at safe gaps that avoid the Whisper and MFA word intervals. Each part gets its own pipeline object. Part work uses worker threads, but TalkNet GPU inference is protected by a lock; do not describe all GPU stages as running simultaneously.

## File map

| File or folder | Role |
| --- | --- |
| kaggle/run.py | Small Kaggle entrypoint that forwards to the root Drive runner and gives a friendly missing-secret message. |
| kaggle_drive_run.py | Kaggle setup and Drive orchestration: install tools, check GPU, validate secret, use rclone, download/restore, launch extraction, mirror completed output, clean successful-run scratch. |
| lip_pipeline.py | Main CLI and per-video pipeline; parses options and calls the preprocessing runner when --preprocess is set. Core version string is 2.3; README calls the Drive workflow version 3.0. Keep that distinction clear. |
| lip_preprocess.py | Audio alignment checkpoints, safe part plan, per-part pipeline work, merge, staging, and ZIP helpers. |
| lip_run.py | Resume/checkpoint logic, batching, progress CSV, model reuse, optional local async stages, per-video completion, and export/Drive sync. |
| lip_audio.py | Extracts audio for ASR/MFA and manages audio metadata/cleanup. |
| lip_chunks.py | Optional fixed-time Whisper windows. The Kaggle launcher leaves this off (transcribe-chunk-seconds defaults to 0). |
| lip_models.py and lip_talknet_worker.py | Whisper/TalkNet model setup, reuse, worker lifecycle, and cleanup. |
| lip_export.py | Writes small NPY/CSV output, frame index, manifests, and completion records. |
| lip_drive.py | Drive sync helpers used by the core pipeline when drive-dir is configured. The Kaggle wrapper has its own rclone mirroring loop. |
| requirements.txt | Python dependencies installed by the runner. |
| tests/, notebooks/, examples/ | Existing checks and usage examples; inspect before adding another example. |

## Kaggle runner contract

- Inputs are Google Drive folder URLs. The runner parses folder IDs; it does not accept Markdown links like [label](url).
- The Kaggle secret label defaults to GDRIVE_TOKEN_JSON. Its value must be the complete rclone OAuth token JSON object with a non-empty refresh_token. Never put credentials in code, docs, logs, or commits.
- The wrapper uses the T4/GPU provided by Kaggle, installs dependencies, then runs the core CLI with --preprocess, --output-style small, --reuse-models, faster-whisper, and the selected parts/workers/batch size.
- Current persistent output is destination Drive/preprocessed/. Per-video frames and index/manifest are copied before that video's .completed marker. Dataset/progress CSVs are mirrored after completed markers are synced.
- Resume uses prior Drive output and completion markers. Preserve the meaning/order of those markers; do not mark a video done before its frame files are present in Drive.
- A successful run removes only the Kaggle scratch video/output folders. Do not add Drive deletion to cleanup.
- Small mouth output defaults to grayscale NPY arrays shaped [29, 96, 96], plus dataset.csv with frame_path, start, end, label, real_frames, and video_id. Keep this contract unless a dataset format change is explicitly requested.
- parts controls safe video/frame-processing divisions after word alignment. transcribe-chunk-seconds is a separate optional Whisper-window setting; it is not enabled by the Kaggle quick start.

## Agent change rules

1. Trace a change through the owning module above and update the README or quick-start cell when flags or file paths change.
2. Preserve resume fingerprints, completion-marker ordering, output schema, and safe word-boundary splits unless the user asks to change them.
3. Treat pip conflict notices as warnings unless a required install/import actually fails. Do not change dependency pins just to silence unrelated Kaggle environment warnings.
4. Do not claim an end-to-end Kaggle/Drive run unless it was actually completed with valid Kaggle secrets and Drive access. State clearly when only code inspection or local checks were done.
5. Do not add or run tests unless the user asks for testing. Never expose or request the OAuth token itself in chat.
