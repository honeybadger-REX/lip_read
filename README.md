# lip_read

Turn talking videos into a lip-reading dataset. Each word gets timestamps and a sequence of 29 grayscale frames saved as `.npy` — choose mouth crops (`[29, 96, 96]`), speaking face crops (`[29, 224, 224]`), or full uncropped frames (`[29, H, W]`).

**Version 2.3 · Experimental**
Use Google Colab with a GPU, Kaggle Notebooks with a GPU, or Linux/WSL with an NVIDIA GPU.

[Example video](examples/download.mp4)

## What Changed (Current Pipeline Behavior)

- **Short words (under 29 frames):** Keeps the spoken word centered and adds **real neighboring video frames** around it (borrowing from the opposite side near video start/end). Falls back to centered padding only if the whole clip has fewer than 29 real frames.
- **Long words (over 29 frames):** Picks **29 frames evenly** across the whole word (`linspace(0, len-1, 29)`), so the start and end aren't lost.
- **Selectable output crop mode (`--crop-mode`):**
  - `mouth` *(default)*: TalkNet speaking face crop (`224×224`) → MediaPipe lip crop (`96×96`) → `[29, 96, 96]` `.npy`.
  - `face`: Keeps the TalkNet speaking face crop directly (**skips MediaPipe**) → `[29, 224, 224]` `.npy`.
  - `full`: No face or mouth crop at all — saves full grayscale video frames for each spoken word (**skips MediaPipe**) → `[29, H, W]` `.npy`.
- **Per-video Google Drive sync & late metadata:** Process locally, and as soon as **all steps for a video succeed**, atomically copy that video's completed frames (`.npy`) to `--drive-dir`. Per-video metadata (`index.csv`, `manifest.json`, `dataset.csv`, `progress.csv`, `.completed/<id>.json`) is written **only after** processing and Drive sync finish — never at the start or for failed/incomplete videos.

## Choose how frames are saved (`--crop-mode`)

Use `--crop-mode` to pick what each word's `.npy` file contains (works in Colab, Kaggle, and local runs):

| Option | What gets saved | `.npy` shape | MediaPipe |
|---|---|---|---|
| `--crop-mode mouth` *(default)* | Cropped lips from the speaking face | `[29, 96, 96]` | Used |
| `--crop-mode face` | Full speaking face from TalkNet (no lip crop) | `[29, 224, 224]` | Skipped (faster) |
| `--crop-mode full` | Full uncropped grayscale video frame (no face or lip crop) | `[29, H, W]` | Skipped (faster) |

**Colab example (save full uncropped frames without face/lip crop):**

```python
!python /content/lip_read/lip_pipeline.py \
  /content/lip_videos \
  /content/lip_work \
  --drive-dir /content/drive/MyDrive/lip_dataset_v23 \
  --preprocess --crop-mode full \
  --transcribe-chunk-seconds 60 --transcribe-overlap 2 \
  --parts 4 --workers 4 --mfa-batch-size 4 --output-style small
```

Replace `--crop-mode full` with `--crop-mode face` to save `224×224` speaking faces, or omit it for the default `96×96` lip crops.

**Important:** Use a separate output / `--drive-dir` folder for each crop mode so `mouth`, `face`, and `full` outputs don't mix.

## Quick start in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → GPU**.
2. Put your videos in a Google Drive folder named `lip_videos` under **My Drive**.
3. Run these cells in order.

**1. Mount Drive**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**2. Install**

```python
%cd /content
!apt-get -qq update
!apt-get -qq install -y ffmpeg wget git bzip2
!git clone https://github.com/honeybadger-REX/lip_read.git
!pip install -q -r /content/lip_read/requirements.txt
```

**3. Prepare videos**

```python
import shutil
from pathlib import Path

source = Path('/content/drive/MyDrive/lip_videos')
assert source.is_dir(), f'Folder not found: {source}'
shutil.copytree(source, '/content/lip_videos', dirs_exist_ok=True)
```

**4. Extract the dataset (local work + sync each finished video to Drive)**

```python
!python /content/lip_read/lip_pipeline.py \
  /content/lip_videos \
  /content/lip_work \
  --drive-dir /content/drive/MyDrive/lip_dataset_v23 \
  --preprocess --crop-mode mouth \
  --transcribe-chunk-seconds 60 --transcribe-overlap 2 \
  --parts 4 --workers 4 --mfa-batch-size 4 --output-style small
```

The first run downloads models and can take a while. Change `--crop-mode mouth` to `face` or `full` if you don't want lip crops (see [Choose how frames are saved](#choose-how-frames-are-saved---crop-mode)). Start with a short video and make sure Drive has enough free space.

## Find and load the results

Results are in `MyDrive/lip_dataset_v23/preprocessed/`.

- `dataset.csv` contains word labels, times, `real_frames`, and relative frame paths (updated only from completed videos).
- `frames/<video_id>/word_XXXXXX.npy` contains one NumPy array per word (`[29, 96, 96]` for `mouth`, `[29, 224, 224]` for `face`, or `[29, H, W]` for `full`).
- `progress.csv` records completed processing status.

```python
import numpy as np
import pandas as pd
from pathlib import Path

root = Path('/content/drive/MyDrive/lip_dataset_v23/preprocessed')
df = pd.read_csv(root / 'dataset.csv')
print(df.head())
if not df.empty:
    frames = np.load(root / df.iloc[0]['frame_path'], allow_pickle=False)
    print(frames.shape)
```

Keep `dataset.csv` and `frames/` together when moving the dataset.

## Resume after a stop

Prepare the same videos again and rerun step 4 with the same input path, output path, `--drive-dir`, and settings. Completed videos already verified in `--drive-dir` (or local `preprocessed/`) are skipped when their fingerprint matches. Colab stops processing when the runtime disconnects.

## Quick start in Kaggle

1. Open [Kaggle Notebooks](https://www.kaggle.com/code) and create a **New Notebook**.
2. In the right **Settings** panel, set:
   - **Accelerator:** **GPU T4 x2** or **GPU P100**
   - **Internet:** **On** (needed to clone the repo and download Whisper, MFA, TalkNet, and MediaPipe models)
3. Upload your videos as a Kaggle Dataset and click **+ Add Input** to attach it (Kaggle mounts input datasets read-only at `/kaggle/input/<your-dataset-name>/`).
4. Run these cells in order.

**1. Install dependencies & clone repo**

*(Clones to `/tmp/lip_read` so `/kaggle/working` stays clean for only your finished dataset output.)*

```python
!apt-get -qq update
!apt-get -qq install -y ffmpeg wget git bzip2
!git clone https://github.com/honeybadger-REX/lip_read.git /tmp/lip_read
!pip install -q -r /tmp/lip_read/requirements.txt
```

**2. Check your input videos**

```python
from pathlib import Path

INPUT_DIR = Path('/kaggle/input/YOUR-DATASET-NAME')  # <-- change this
assert INPUT_DIR.is_dir(), f'Folder not found: {INPUT_DIR}'
videos = [p for p in INPUT_DIR.rglob('*') if p.suffix.lower() in {'.mp4', '.mkv', '.webm', '.mov'}]
print('Found videos:', len(videos))
assert videos, 'No videos found in INPUT_DIR'
```

**3. Extract the dataset (scratch in `/tmp`, completed videos saved to `/kaggle/working`)**

*(Sets `LIP_READ_HOME=/tmp/lip_read_models` so downloaded models don't eat into Kaggle's 20 GB `/kaggle/working` output quota. Only completed videos and their metadata are written to `/kaggle/working/lip_dataset_v23/preprocessed/`.)*

```python
!LIP_READ_HOME=/tmp/lip_read_models python /tmp/lip_read/lip_pipeline.py \
  /kaggle/input/YOUR-DATASET-NAME \
  /tmp/lip_work \
  --drive-dir /kaggle/working/lip_dataset_v23 \
  --preprocess --crop-mode mouth \
  --transcribe-chunk-seconds 60 --transcribe-overlap 2 \
  --parts 4 --workers 4 --mfa-batch-size 4 --output-style small
```

Change `--crop-mode mouth` to `face` (224×224 speaking face) or `full` (full uncropped grayscale frame) if desired.

**4. Check the saved results**

```python
import numpy as np
import pandas as pd
from pathlib import Path

root = Path('/kaggle/working/lip_dataset_v23/preprocessed')
df = pd.read_csv(root / 'dataset.csv')
print(df.head())
if not df.empty:
    frames = np.load(root / df.iloc[0]['frame_path'], allow_pickle=False)
    print(frames.shape)
```

Click **Save Version → Save & Run All** (or download files directly from the Output pane) so Kaggle keeps `/kaggle/working/lip_dataset_v23/`.

### Resume after a Kaggle session stops

1. Attach your previous notebook version's Output dataset via **+ Add Input**.
2. Copy the already-completed `preprocessed/` folder into `/kaggle/working/lip_dataset_v23/preprocessed` (because `/kaggle/input` is read-only):

```python
import shutil
from pathlib import Path

prev = Path('/kaggle/input/PREVIOUS-OUTPUT-DATASET/lip_dataset_v23/preprocessed')
dst = Path('/kaggle/working/lip_dataset_v23/preprocessed')
assert prev.is_dir(), f'Folder not found: {prev}'
shutil.copytree(prev, dst, dirs_exist_ok=True)
```

3. Rerun cell 3 with the **same** input path, `--drive-dir`, and settings — videos already verified in `/kaggle/working/lip_dataset_v23/preprocessed/` are skipped automatically.

> **Note:** Kaggle does not support `google.colab.drive.mount()`. On Kaggle, `--drive-dir /kaggle/working/lip_dataset_v23` gives you the same atomic per-video sync + late metadata guarantee into Kaggle Output. If you also want files pushed straight to Google Drive, use `rclone` on `/kaggle/working/lip_dataset_v23` or download the saved Kaggle Output.

## Run locally in VS Code

Use Linux or [WSL](https://learn.microsoft.com/windows/wsl/install) on Windows, with an NVIDIA GPU and working GPU drivers.

```bash
sudo apt update
sudo apt install -y git ffmpeg wget bzip2 python3-venv
git clone https://github.com/honeybadger-REX/lip_read.git
cd lip_read
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p videos
```

Put videos in `videos/`, then run:

```bash
python lip_pipeline.py videos output --preprocess --output-style small
```

Results are in `output/preprocessed/`. Add `--drive-dir /path/to/drive_output` to sync each completed video atomically to a separate destination.

## How it works

[Whisper](https://github.com/openai/whisper) transcribes speech, [MFA](https://montreal-forced-aligner.readthedocs.io/) refines word times, [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD) identifies the speaking face, and [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) helps crop the lips. The pipeline groups frames by word.

---

## AI Agent Map (Codebase Guide)

This section is written for AI agents and maintainers to quickly navigate, understand invariants, and make safe changes without re-reading the whole repository every time.

### 1. File Inventory

| File | Role | Key Symbols |
|---|---|---|
| `lip_pipeline.py` | CLI entry point, core stage functions, legacy (non-`--preprocess`) pipeline, frame windowing & lip cropping | `main()`, `LipPipeline`, `CROP_MODES`, `_expected_frame_shape()`, `ensure_drive_mounted()`, `whisper_step()`, `mfa_step()`, `setup_talknet()`, `speaking_faces()`, `expand_word_frames()`, `sample_indices()`, `talknet_step()`, `lip_points()`, `crop_word()`, `fit_frames()`, `kill()` |
| `lip_run.py` | Orchestrator for `--preprocess` mode: batching, optional async queues, model reuse, resume checks, Drive sync, and late metadata writes | `run_pipeline()`, `prepare_batch_audio()`, `align_batch()`, `finish_video()`, `in_colab()`, `in_kaggle()`, `_small_done()`, `_clean_work()` |
| `lip_preprocess.py` | Timestamp-safe splitting, staging manifests, ZIP archiving, progress tracking, and per-video/per-part processing | `source_fingerprint()`, `video_keys()`, `plan_parts()`, `relative_words()`, `process_part()`, `preprocess_video()`, `prepare_video_state()`, `alignment_source()`, `alignment_needs_audio()`, `transcribe_video()`, `archive_video()`, `write_zip()`, `read_archive_summary()`, `read_archived_table()`, `work_snapshot()`, `ProgressTracker`, `atomic_json()`, `save_dataframe()`, `video_duration()`, `cut_video()`, `run_preprocessed()` |
| `lip_audio.py` | Extracts 16 kHz mono PCM WAV audio per video, tracks source metadata, and safely removes WAV after MFA alignment | `prepare_audio()`, `remove_processed_audio()`, `needs_alignment_audio()`, `has_audio_files()`, `_valid_wav()` |
| `lip_chunks.py` | Overlapping fixed-time transcription windows for long videos with per-window JSON checkpoints and duplicate removal | `make_windows()`, `merge_words()`, `transcribe_windows()` |
| `lip_models.py` | Reusable Whisper (`openai` / `faster-whisper`) session and persistent TalkNet subprocess client with CPU offloading | `WhisperSession`, `TalkNetWorker` |
| `lip_talknet_worker.py` | Subprocess worker hosting cached S3FD + TalkNet models; communicates over stdin/stdout with `LIP_WORKER {...}` JSON lines | `run()` (module-level stdin loop) |
| `lip_export.py` | Exports per-word `[T, 96, 96]` `.npy` arrays, atomic per-video `index.csv`/`manifest.json`, and shared `dataset.csv` | `FIELDS`, `export_frames()`, `frame_export_exists()`, `write_dataset_csv()`, `export_existing()`, `legacy_fingerprint()` |
| `lip_drive.py` | Atomic per-video sync to Google Drive (`--drive-dir`); copies & verifies `.npy` files before writing metadata and swapping into place, with O(1) incremental CSV updates | `sync_video_to_drive()`, `is_video_done_in_drive()`, `DriveCsvWriter`, `update_drive_dataset_csv()` |
| `requirements.txt` | Python dependencies (PyTorch, Whisper, MediaPipe, SceneDetect `<0.7`, OpenCV, NumPy, SciPy, Pandas, etc.) | — |
| `examples/download.mp4` | Sample talking video (~13 MB binary) | — |
| `tests/test_audio.py` | Unit tests for `lip_audio.py` | `AudioTests` |
| `tests/test_export.py` | Unit tests for `lip_export.py` | `ExportTests` |
| `tests/test_fast_pipeline.py` | Unit tests for `lip_models.py`, `lip_run.py`, and `--video-frames-once` | `FastPipelineTests` |
| `tests/test_preprocess.py` | Unit tests for `lip_preprocess.py`, `lip_chunks.py`, `lip_pipeline.py` helpers | `SplitTests` |
| `tests/test_windowing_and_drive.py` | Unit tests for `expand_word_frames`, `fit_frames`, `sample_indices`, `crop_word(..., core_slice=...)`, `lip_drive.py`, `DriveCsvWriter`, nested `WhisperSession.use()`, late metadata / Drive resume, Kaggle checks, and `--crop-mode` | `WindowingTests`, `DriveSyncTests`, `CropModeTests`, `PerformanceOptimizationTests` |

### 2. Import Dependency Graph

```text
lip_pipeline.py  (CLI entry; imports lip_audio, lip_drive, lip_export, lip_models; lazy-imports lip_preprocess.run_preprocessed)
  └── lip_preprocess.py  (imports lip_audio, lip_export; lazy-imports lip_chunks, lip_run)
        └── lip_run.py   (imports lip_audio, lip_drive, lip_export, lip_models, lip_preprocess)
              ├── lip_drive.py   (imports lip_export)
              ├── lip_models.py  (spawns lip_talknet_worker.py)
              ├── lip_audio.py   (stdlib only + ffmpeg subprocess)
              └── lip_export.py  (numpy + stdlib)
lip_chunks.py  (imports lip_preprocess.atomic_json; lazy-imports lip_models.WhisperSession)
```

### 3. End-to-End Execution Flow (`--preprocess` mode, recommended)

```text
1. CLI parse (lip_pipeline.main)
      │
      ▼
2. Setup & resume check (lip_run.run_pipeline)
   • ensure_drive_mounted(input, output, drive_dir)
   • Assign stable video IDs (prep.video_keys — disambiguates duplicate stems via SHA-256)
   • Compute source_fingerprint (format_version=2; excludes drive_dir for portability)
   • Skip videos already complete locally OR verified in drive_dir (is_video_done_in_drive)
      │
      ▼  (per batch of --mfa-batch-size videos)
3. Audio prep (lip_run.prepare_batch_audio → lip_audio.prepare_audio)
   • ffmpeg → local output/preprocessed/audio/<video_id>.wav (16 kHz mono PCM16)
   • Tracks source video stats in audio_metadata/<video_id>.json
      │
      ▼
4. ASR + Forced Alignment (lip_run.align_batch)
   • Holds Whisper on GPU across the entire batch via nested WhisperSession.use() depth counter
   • Whisper (whole video or lip_chunks.transcribe_windows if --transcribe-chunk-seconds > 0)
     → .work/<id>/source/<stem>/align.json
   • MFA (batched; retries individually if a batch fails)
     → adds mfa_start / mfa_end to align.json
   • Writes .work/<id>/alignment_complete.json and deletes temp WAV
      │
      ▼  (per video)
5. Split & Face/Lip Extraction (lip_run.finish_video → lip_preprocess.preprocess_video)
   • plan_parts(): finds silence gaps protecting both Whisper and MFA word bounds
   • Either whole-video TalkNet (--video-frames-once) or parallel parts (--parts / --workers)
   • talknet_step(..., target_frames=frames, crop_mode=...):
       - Symlinks video into temp dir (falls back to copy on OS error)
       - Checks MIN_VISIBLE (0.8) on core word frames ONLY
       - Short word (< target_frames): expand_word_frames() pulls real neighboring frames
         symmetrically (borrowing from the opposite side near start/end)
       - Long word (> target_frames) in face/full mode: sample_indices() BEFORE decoding/resizing
       - LRU caches decoded JPEGs (128 frames) to avoid repeated cv2.imread() calls
       - Saves uncompressed ZIP_STORED faces.npz (224×224 face or full grayscale frame)
       - Stores core_start, core_end, core_frames in align_clean.json
   • crop_step() → skipped (writes lightweight mouth.json) when --crop-mode is face/full;
     in mouth mode runs crop_word(..., core_slice=(core_start, core_end)):
       - Uses landmark_cache so shared context frames are detected once
       - Checks visibility & median mouth box size on core word frames
       - Smooths mouth center with 5-frame moving average, resizes to 96×96 → mouth.npz
   • build_table() → reads mouth.npz (mouth mode) or faces.npz (face/full modes),
     applies fit_frames(clip, target_frames):
       - len > n: np.round(np.linspace(0, len-1, n)) (keeps start & end!)
       - len < n: centered black-pad fallback (only if video lacks enough real frames)
       - len == n: as-is
       - Saves data_<frames>f.pkl
      │
      ▼
6. Local Export (lip_export.export_frames)
   • Writes word_XXXXXX.npy + index.csv + manifest.json into frames/.tmp-*
   • Atomically os.replace() → local output/preprocessed/frames/<video_id>/
   • Large style: also verifies and writes <video_id>.zip
   • Small style: writes .completed/<video_id>.json
      │
      ▼
7. Google Drive Sync & Late Metadata (ONLY after steps 3–6 succeed!)
   • If --drive-dir is set (serialized on a 1-worker background thread so GPU stays busy):
       1. lip_drive.sync_video_to_drive(): copies & size-verifies all .npy files
          into drive_output/frames/.tmp-<id>-* FIRST
       2. Copies index.csv and manifest.json into temp dir LAST, then os.replace()
       3. Copies <id>.zip (large) or writes .completed/<id>.json (small)
       4. DriveCsvWriter.append_video(): reads ONLY local index.csv (O(1) Drive I/O)
          and atomically rewrites drive_output/dataset.csv
       5. Records 'complete' in drive_output/progress.csv
   • Records 'complete' in local progress.csv and rebuilds local dataset.csv
   • Failed videos NEVER create Drive frame folders, Drive progress rows, or dataset.csv rows
```

### 4. Output Directory Layout

```text
<output>/preprocessed/
  ├── dataset.csv                  # Shared training CSV (built only from completed videos)
  ├── progress.csv                 # Run status log
  ├── frames/
  │     └── <video_id>/
  │           ├── word_000000.npy  # uint8 [T, 96, 96]
  │           ├── ...
  │           ├── index.csv        # Columns: frame_path,start,end,label,real_frames,video_id
  │           └── manifest.json    # {signature: sha256(fingerprint), rows: N}
  ├── .completed/<video_id>.json   # Small-style completion record (written after export)
  ├── <video_id>.zip               # Large-style archive (data_<N>f.pkl + work/ + summary.json)
  ├── _combined_dataset_<N>f.zip   # Combined pickle (large style, unless --no-combine)
  ├── audio/                       # Temporary WAVs (deleted after MFA)
  ├── audio_metadata/<id>.json     # Tracks source video stats for safe WAV cleanup
  └── .work/<video_id>/            # Staging checkpoints (removed after export unless --keep-work)
```

When `--drive-dir` is set, `<drive-dir>/preprocessed/` contains **only** completed artifacts (`frames/<video_id>/`, `dataset.csv`, `progress.csv`, and either `.completed/<video_id>.json` or `<video_id>.zip`) — no `.work/`, no `audio/`, no `audio_metadata/`, and no partial files.

### 5. Key Invariants (Do Not Break)

1. **Frame contract:** `lip_export.export_frames()` enforces numeric `[T, H, W]` arrays (`H, W >= 1`), `0 <= start <= end` finite floats, and `0 < real_frames <= len(frames)`. When `expected_shape` is passed (`(96, 96)` for `mouth`, `(224, 224)` for `face`, `None` for `full`), it also checks `frames.shape[1:] == expected_shape`. CSV `FIELDS` are `('frame_path', 'start', 'end', 'label', 'real_frames', 'video_id')`.
2. **Core vs. context frames:** Visibility thresholds (`MIN_VISIBLE = 0.8`) in `talknet_step()` and `crop_word()` MUST be evaluated on the word's own frames (`core_start:core_end`), not on added context frames.
3. **No premature Drive metadata:** Never write `index.csv`, `manifest.json`, `.completed/<id>.json`, `dataset.csv`, or Drive `progress.csv` before all `.npy` frame files for that video are copied and size-verified in Drive. Use sibling `.tmp-*` directories and `os.replace()` so Drive FUSE mounts stay atomic on the same filesystem.
4. **Fingerprint versioning:** `lip_preprocess.source_fingerprint()` uses `format_version=2`. Bump `format_version` whenever changing frame extraction/windowing semantics so old checkpoints aren't mixed with new ones. Keep `drive_dir` **out** of the fingerprint so Drive resume is portable.
5. **Safe audio deletion:** `lip_audio.remove_processed_audio()` only deletes the generated `<video_id>.wav` matched in `audio_metadata/<video_id>.json`; never touch input videos.
6. **Colab/Kaggle constraint:** `--async-stages` is rejected when `lip_run.in_colab()` or `lip_run.in_kaggle()` is `True`. On Kaggle, keep `LIP_READ_HOME` and local `output` under `/tmp/` and set `--drive-dir /kaggle/working/...` so downloaded models and staging files don't consume the 20 GB output quota.
7. **Thread/GPU safety:** All TalkNet runs are serialized behind `gpu_lock`. `TalkNetWorker` is single-caller sequential.
8. **Backwards-compatible `talknet_step` signature:** `process_part()` passes `target_frames=frames` as a keyword argument. Keep mocks accepting `**kwargs` or `target_frames`.

### 6. CLI Flags Quick Reference (`lip_pipeline.py`)

| Flag | Default | Purpose |
|---|---|---|
| `input` | required | Folder containing `.mp4`/`.mkv`/`.webm`/`.mov` videos |
| `output` | required | Local working & output folder |
| `--skip-completed` | off | Skip videos that already have a complete verified export in output or `--drive-dir` even if speed flags or file timestamps changed |
| `--drive-dir` | `None` | Destination folder for completed videos (Google Drive mount in Colab, or `/kaggle/working/...` in Kaggle); synced atomically after finishing |
| `--crop-mode` | `mouth` | `mouth` = 96×96 lip crop (TalkNet + MediaPipe); `face` = 224×224 speaking face crop (skips MediaPipe); `full` = uncropped grayscale frames (skips MediaPipe) |
| `--frames` | `29` | Target frames per word |
| `--batch` | `10` | Videos per batch (legacy non-`--preprocess` mode) |
| `--preprocess` | off | Enables timestamp-safe splitting & `lip_run.py` orchestrator |
| `--parts` / `--workers` | `4` / `4` | Split parts per video and parallel crop workers |
| `--log-every` | `3` | Flush local `progress.csv` every N videos |
| `--output-style` | `large` | `small` = NPY + CSV; `large` = also ZIP/pickle |
| `--no-combine` | off | Skip `_combined_dataset_<N>f.zip` in `large` mode |
| `--keep-work` | off | Keep `.work/<video_id>/` after successful export |
| `--transcribe-chunk-seconds` / `--transcribe-overlap` | `0` / `2` | Overlapping Whisper windows (`0` = whole video) |
| `--reuse-models` | off | Keep Whisper, TalkNet, and detector loaded (offload to CPU between jobs) |
| `--asr-backend` / `--asr-batch-size` | `openai` / `1` | `openai` or `faster-whisper` (batch > 1 requires `faster-whisper`) |
| `--mfa-batch-size` | `4` | Videos per MFA alignment batch |
| `--async-stages` / `--queue-depth` | off / `2` | Overlap audio/align/finish locally (rejected in Colab) |
| `--video-frames-once` | off | Run TalkNet once per video instead of once per split part |

### 7. Where to Make Common Changes

| Goal | File(s) to Edit |
|---|---|
| Change short-word expansion or frame sampling | `lip_pipeline.py` (`expand_word_frames`, `talknet_step`, `fit_frames`) + bump `format_version` in `lip_preprocess.py` |
| Change output crop mode (`mouth` / `face` / `full`) | `lip_pipeline.py` (`CROP_MODES`, `_expected_frame_shape`, `talknet_step`, `crop_step`, `build_table`), `lip_run.py` (`_expected_frame_shape`), `lip_export.py` (`export_frames`) |
| Change lip crop size, margin, or smoothing | `lip_pipeline.py` (`SIZE`, `SCALE`, `MIN_VISIBLE`, `lip_points`, `crop_word`) |
| Change Whisper model or prompt options | `lip_models.py` (`WhisperSession`) |
| Change MFA language/dictionary or chunking | `lip_pipeline.py` (`mfa_step`) |
| Change TalkNet scoring or face box padding | `lip_pipeline.py` (`speaking_faces`, `talknet_step`) / `lip_talknet_worker.py` |
| Change CSV columns or `.npy` export format | `lip_export.py` (`FIELDS`, `export_frames`, `write_dataset_csv`) |
| Change Drive sync behavior or when metadata writes | `lip_drive.py` (`sync_video_to_drive`, `is_video_done_in_drive`) & `lip_run.py` (`run_pipeline`) |
| Add a new CLI flag | `lip_pipeline.py` (`main`) → pass into `lip_preprocess.run_preprocessed` → `lip_run.run_pipeline` |
| Change video splitting rules | `lip_preprocess.py` (`plan_parts`, `cut_video`) |

### 8. Running Tests

```bash
python -m unittest discover -s tests -v
```

Tests mock Whisper/MFA/TalkNet/MediaPipe and do not require a GPU or ffmpeg.
