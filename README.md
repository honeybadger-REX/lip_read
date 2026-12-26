# lip_read

Turns talking videos into a lip reading dataset: word, times and lip frames.

**Version 2.3** · [Quick start](#version-23-quick-start)

## Version 2.3 quick start

Open [Google Colab](https://colab.research.google.com/), create a notebook and select **Runtime → Change runtime type → GPU**. Run each cell in order.

### 1. Mount your Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 2. Install the project

```python
%cd /content
!apt-get -qq update
!apt-get -qq install -y ffmpeg wget git bzip2
!git clone https://github.com/honeybadger-REX/lip_read.git
!pip install -q -r /content/lip_read/requirements.txt
```

If the repository is already cloned, run `!git -C /content/lip_read pull --ff-only` to update it. Check the version and GPU with the following cell.

```python
!python /content/lip_read/lip_pipeline.py --version
!nvidia-smi
```

### 3. Prepare videos

Put your videos in `MyDrive/lip_videos`. Copy them to the Colab runtime for processing while preserving their timestamps.

```python
import shutil
from pathlib import Path

source = Path('/content/drive/MyDrive/lip_videos')
assert source.is_dir(), f'Folder not found: {source}'
shutil.copytree(source, '/content/lip_videos', dirs_exist_ok=True)
```

If your videos are inside shared ZIPs, use the [shared ZIP instructions](#using-shared-zips) instead of the copy cell.

### 4. Extract the dataset

```python
!python /content/lip_read/lip_pipeline.py \
  /content/lip_videos \
  /content/drive/MyDrive/lip_dataset_chunked \
  --preprocess \
  --transcribe-chunk-seconds 60 \
  --transcribe-overlap 2 \
  --parts 4 \
  --workers 4 \
  --log-every 3 \
  --no-combine
```

Results appear in `MyDrive/lip_dataset_chunked/preprocessed/` as video ZIPs, `dataset.csv`, `frames/`, and `progress.csv`. Start with a short video to check the output. The first run downloads models and the GPU workflow is still experimental.

### What the command means

| Line or option | Meaning |
|---|---|
| `!python /content/lip_read/lip_pipeline.py` | Starts the program in Colab. |
| `/content/lip_videos` | Folder containing input videos. |
| `/content/drive/MyDrive/lip_dataset_chunked` | Output folder in your Drive. |
| `--preprocess` | Enables the split, process, merge and ZIP workflow. |
| `--transcribe-chunk-seconds 60` | Uses 60-second core windows before Whisper. |
| `--transcribe-overlap 2` | Adds up to two seconds of context on either side of each window. |
| `--parts 4` | Requests up to four timestamp-based parts after alignment. |
| `--workers 4` | Uses up to four part workers. TalkNet GPU work runs one at a time. |
| `--log-every 3` | Saves the CSV log after three completed or failed videos. |
| `--no-combine` | Skips the large combined ZIP. Per-video ZIPs are still saved. |
| `\` | Continues the command onto the next line. |

### Using shared ZIPs

Add a shortcut to the shared folder in **My Drive** and name it `lip_video_for_data`. You need permission to read the original folder. After mounting Drive, run this cell in place of the copy cell in step 3.

```python
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import os, shutil, zipfile

source = Path('/content/drive/MyDrive/lip_video_for_data')
target = Path('/content/lip_videos')
target.mkdir(parents=True, exist_ok=True)
archives = sorted(source.glob('*.zip'))
assert archives, f'No ZIPs found in {source}'
extensions = {'.mp4', '.mkv', '.mov', '.webm'}
for a, archive in enumerate(archives):
    with zipfile.ZipFile(archive) as z:
        for n, item in enumerate(sorted(z.infolist(), key=lambda x: x.filename)):
            name = PurePosixPath(item.filename.replace('\\', '/')).name
            if item.is_dir() or Path(name).suffix.lower() not in extensions:
                continue
            dest = target / f'zip{a:03d}_{n:06d}_{name}'
            if not dest.exists() or dest.stat().st_size != item.file_size:
                tmp = dest.with_name(dest.name + '.part')
                with z.open(item) as src, tmp.open('wb') as out:
                    shutil.copyfileobj(src, out)
                os.replace(tmp, dest)
            stamp = datetime(*item.date_time, tzinfo=timezone.utc).timestamp()
            os.utime(dest, (stamp, stamp))
print('Videos ready:', sum(p.suffix.lower() in extensions for p in target.iterdir()))
```

The cell extracts videos inside the top-level ZIPs, including videos in their subfolders. It does not unpack ZIPs nested inside other ZIPs. Check for duplicate video content across archives before processing the full dataset.

After a Colab reset, mount Drive and prepare the videos again using the same paths and settings. Saved ZIPs and checkpoints can be reused. Drive access and runtime availability are required.

```mermaid
flowchart LR
    A[🎬 Videos] --> B[🟦 Whisper<br/>words + times]
    B --> C[🟨 MFA<br/>better times]
    C --> D[🟥 TalkNet<br/>speaking face]
    D --> E[🟩 MediaPipe<br/>lip crop]
    E --> F[💾 DataFrame<br/>of tensors]
```

## Version 2.3 performance options

These options require `--preprocess`. Start with a short video and use a new output folder when changing transcription or frame-processing settings. End-to-end GPU performance and output quality still need benchmarking.

### Local VS Code / Linux or WSL

```bash
python lip_pipeline.py videos output_fast \
  --preprocess --async-stages --queue-depth 2 \
  --mfa-batch-size 4 --parts 4 --workers 2 \
  --video-frames-once --output-style small
```

`--async-stages` overlaps audio preparation and alignment for upcoming batches with video processing. The queue is bounded by `--queue-depth`. GPU jobs are serialized on the single GPU. This option is disabled in Colab.

### Google Colab

Run the setup and Drive mounting cells in the quick start first. Colab uses the sequential stage scheduler.

```python
!python /content/lip_read/lip_pipeline.py \
  /content/lip_videos /content/drive/MyDrive/lip_dataset_v23 \
  --preprocess --transcribe-chunk-seconds 60 --transcribe-overlap 2 \
  --parts 4 --workers 4 --mfa-batch-size 4 --output-style small
```

### Selectable settings

| Option | Behavior |
|---|---|
| `--reuse-models` | Reuses Whisper, TalkNet and S³FD models. Offloads them to CPU between jobs to free GPU memory. This uses additional RAM and transfers can take time. |
| `--asr-backend faster-whisper --asr-batch-size 4` | Enables batched inference within each audio file/window. Install with `pip install faster-whisper` first. The backend uses different transcription settings and may change words or timestamps. |
| `--mfa-batch-size 4` | Aligns up to four videos in one MFA run. A failed batch is retried one video at a time. Default is 4. |
| `--video-frames-once` | Runs one TalkNet pass on the whole video, caches MediaPipe landmarks per frame, then assigns words to timestamp parts. It avoids separate TalkNet runs per part. Long videos may need more RAM and disk. The upstream TalkNet demo still creates intermediate video frames internally. |
| `--workers 4` | Controls parallel part workers when `--video-frames-once` is off. Try smaller values on a limited CPU. |
| `--output-style small` | Saves `dataset.csv` and per-word `.npy` files without final video ZIPs or pickles. Completed staging files are removed unless `--keep-work` is set. |
| `--output-style large` | Keeps the previous ZIP/pickle and intermediate output, plus the CSV and `.npy` files. This is the default. |

The small format stores resume information in `.completed/` and per-video indices in `frames/`. Copy `dataset.csv` and `frames/` together to load the relative paths on another machine. Many small files can be slow on Drive. For a single video or limited RAM, start without `--reuse-models` and `--video-frames-once`.

The optional batched backend uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Compare word labels, timestamp alignment, retained samples, runtime and peak memory on the same videos before choosing a configuration.

## Models and sources

The current pipeline uses the following tools and model files.

| Model or tool | Role in `lip_read` | Sources |
|---|---|---|
| OpenAI Whisper `large-v3` | Transcribes English speech and provides initial word timestamps. | [Source code](https://github.com/openai/whisper) · [Model card](https://huggingface.co/openai/whisper-large-v3) |
| Montreal Forced Aligner (MFA) | Aligns the transcript to the audio to refine word boundaries. | [Documentation](https://montreal-forced-aligner.readthedocs.io/en/latest/) · [US English acoustic model](https://mfa-models.readthedocs.io/en/latest/acoustic/English/English%20%28US%29%20ARPA%20acoustic%20model%20v2_0_0a.html) · [US English dictionary](https://mfa-models.readthedocs.io/en/latest/dictionary/English/English%20%28US%29%20ARPA%20dictionary%20v2_0_0.html) |
| TalkNet-ASD, pretrained TalkSet | Scores which face is speaking. | [Source and pretrained model instructions](https://github.com/TaoRuijie/TalkNet-ASD#an-asd-demo-with-pretrained-talknet-model) · [TalkNet paper](https://arxiv.org/abs/2107.06592) |
| S³FD | Detects faces inside the TalkNet workflow. | [Original project](https://github.com/sfzhang15/SFD) · [TalkNet detector implementation](https://github.com/TaoRuijie/TalkNet-ASD/tree/main/model/faceDetector/s3fd) |
| MediaPipe Face Landmarker | Finds facial landmarks used to crop the mouth. | [Python guide](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) · [Model file](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) |

### Alternative under consideration

[WhisperX](https://github.com/m-bain/whisperX) combines Whisper-based transcription with a separate alignment model. It could replace the Whisper + MFA stages after integration and evaluation. The current `lip_read` code does not use WhisperX.

## Version 2 workflow — divide and conquer

Use the word timestamps in the alignment JSON to divide a long video into smaller chunks, process the chunks, and merge the results in time order.

1. **Divide** — Read each word's `start` and `end` times from JSON. Group nearby words into manageable chunks, preferably cutting at pauses between words. Keep the original timestamps and each chunk's time offset.
2. **Process** — Extract the frames for each chunk and match them to the word intervals. Crop the mouth in each frame, then stack the frames for each word in chronological order into a tensor of shape `[T, 96, 96]`.
3. **Merge** — Combine the word records from the chunks using their original word order and timestamps. If chunks overlap, use stable word IDs to remove duplicates. Apply the configured padding or trimming when writing the final tensors.

This workflow is available through the optional `--preprocess` mode. Without it, the original whole-video workflow remains available. The new mode is experimental and still needs an end-to-end GPU run.

### Portable frame files and CSV

The pipeline also writes `dataset.csv` beside the video ZIPs. Each row points to a NumPy file containing one word's lip frames. Paths are relative to the folder containing `dataset.csv`, so the dataset can be moved to Kaggle or another computer.

```text
preprocessed/
├── dataset.csv
├── frames/
│   └── video_id/
│       ├── word_000000.npy
│       ├── word_000001.npy
│       ├── index.csv
│       └── manifest.json
└── video_id.zip
```

The CSV columns are `frame_path`, `start`, `end`, `label`, `real_frames`, and `video_id`. Start and end are seconds on the original video timeline. No absolute machine paths are included in this CSV. The original pickle and ZIP outputs remain available. The separate NumPy files require additional storage.

To export existing results without running the models again, run this after updating the repository. Point it to the folder containing the video ZIPs or the original per-video pickle folders.

```python
!python /content/lip_read/lip_export.py /content/drive/MyDrive/lip_dataset_chunked/preprocessed
```

Use `--frames` if the original data used a frame count other than 29. Copy `dataset.csv` and the `frames/` folder together to preserve the relative paths. For example, load one word with pandas and NumPy.

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/content/drive/MyDrive/lip_dataset_chunked/preprocessed')
df = pd.read_csv(root / 'dataset.csv')
frames = np.load(root / df.iloc[0]['frame_path'], allow_pickle=False)
print(df.iloc[0]['label'], frames.shape)
```

### Audio extraction and metadata

The pipeline extracts one mono 16 kHz WAV per video for Whisper and MFA. It keeps the source video unchanged and never combines the audio files. In preprocessing mode the folders are under `preprocessed/`.

```text
preprocessed/
├── audio/                 # Temporary per-video WAV files
├── audio_metadata/        # Per-video JSON files, retained after alignment
├── progress.csv
└── video_id.zip
```

Each metadata JSON records `video_path`, `audio_path`, source size and modification time, and `status`. After Whisper and MFA finish, the generated WAV is removed and the status becomes `removed_after_alignment`. If either stage fails, the WAV and metadata are retained for a retry. Existing untracked WAV files are not overwritten. Previously created staging files are left alone.

The small `has_audio_files(folder)` helper in `lip_audio.py` checks whether a folder contains WAV files. The pipeline also checks the individual video’s metadata and WAV before reusing a checkpoint.

### Optional overlapping transcription windows

Set `--transcribe-chunk-seconds 60 --transcribe-overlap 2` to divide the source timeline into fixed 60-second windows before Whisper. Each window includes up to two seconds of context on each side. Whisper uses one loaded model across the windows and saves a checkpoint after each window.

The pipeline maps word times back to the original video, removes overlap duplicates, and runs MFA on the merged transcript. It then uses the aligned timestamps to plan the `--parts` video chunks for TalkNet and mouth-frame extraction. The original video remains the frame source, so it does not need to be re-encoded and joined between transcription windows.

Use `--transcribe-chunk-seconds 0` or omit it for the original whole-video transcription. Windowing can change recognition near boundaries and may or may not be faster. Compare both modes on a short video first. Use a different output folder when changing transcription settings.

Preprocessing assigns distinct IDs to files with duplicate names in different folders. The IDs appear in output ZIP names and the `video_id` column. Identical video content is not automatically deduplicated.

### Run preprocessing in Google Colab

Mount Drive and keep the input videos in `MyDrive/lip_videos`. Run the following after installing the repository requirements and switching to a GPU runtime.

```python
from google.colab import drive
drive.mount('/content/drive')
!python lip_read/lip_pipeline.py /content/drive/MyDrive/lip_videos /content/drive/MyDrive/lip_dataset_chunked --preprocess --transcribe-chunk-seconds 60 --transcribe-overlap 2 --parts 4 --workers 4 --log-every 3
```

`--parts` selects the requested number of chunks per video, such as 2, 3, 4 or 5. The default is 4. The splitter uses the earliest start and latest end from the available Whisper and MFA timestamps to protect words. If words overlap or there are too few safe boundaries, it uses fewer chunks.

`--workers` sets the number of part-processing threads. Each part gets its own pipeline object. TalkNet GPU work is serialized to reduce GPU memory pressure, while other part work can overlap. Increase workers cautiously on a limited runtime.

`--log-every` saves `progress.csv` after that many videos finish or fail. The default is 3, and remaining log entries are saved on normal exit. Completed parts are staged for resuming if processing stops before the ZIP is ready.

The output path is used directly. With the Drive path above, results and checkpoints are stored under `MyDrive/lip_dataset_chunked/preprocessed/`. Each video produces one ZIP in that folder. The ZIP contains `data_29f.pkl`, a summary and the generated intermediate files under `work/`. The DataFrame includes the original video name, source path, video ID, word ID, original timestamps, part number and boundaries, and mouth frames.

The pipeline verifies each ZIP before removing its staging directory. Use `--keep-work` to retain staging files for debugging. Unfinished videos can resume from `.work`. Existing older output folders are left untouched.

`_combined_dataset_29f.zip` contains the merged `dataset_29f.pkl` for completed videos in the current input folder. Use `--no-combine` to skip this potentially memory-intensive step. The CSV progress log stays beside the ZIPs.

After each video, `kill()` runs garbage collection and releases unused PyTorch CUDA cache in the current process. Live tensors still referenced by Python and memory owned by other processes remain allocated.

To load a video without extracting its ZIP, use the following in Python with a trusted archive.

```python
import zipfile
import pandas as pd

with zipfile.ZipFile('preprocessed/video_name.zip') as archive:
    with archive.open('data_29f.pkl') as data:
        df = pd.read_pickle(data)
```

Saved Drive files remain available if the laptop or Colab session stops. Processing itself stops if the runtime shuts down. Rerun with the same input paths and settings to resume.

Mount Google Drive in a Colab notebook cell with `from google.colab import drive` and `drive.mount('/content/drive')` before launching the script. The script checks the mount and cannot mount Drive from a separate Python process.

To keep downloaded tools and models across Colab sessions too, optionally set `LIP_READ_HOME` to a Drive folder before starting the script. Loading models from Drive can be slower than loading them locally.

```python
import os
os.environ['LIP_READ_HOME'] = '/content/drive/MyDrive/lip_read_models'
```

## Example video

[Watch the example video](examples/download.mp4). To use it as input, copy it into the videos folder from the repository root.

```bash
mkdir -p videos
cp examples/download.mp4 videos/
```

You need an **NVIDIA GPU** and Linux (Colab, Ubuntu, or WSL on Windows).

## Original whole-video workflow in Google Colab

Set **Runtime → Change runtime type → T4 GPU**, then run:

```python
!git clone https://github.com/honeybadger-REX/lip_read
!pip install -q -r lip_read/requirements.txt
```

```python
from google.colab import drive
drive.mount('/content/drive')
!python lip_read/lip_pipeline.py /content/test_folder /content/drive/MyDrive/lip_dataset
```

## Original whole-video workflow in VS Code

On Windows, install [WSL](https://learn.microsoft.com/windows/wsl/install) and the VS Code **WSL** extension, and open VS Code inside WSL. In the terminal:

```bash
sudo apt update && sudo apt install -y git ffmpeg wget python3-venv
git clone https://github.com/honeybadger-REX/lip_read
cd lip_read
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python lip_pipeline.py videos output
```

Put your videos in the `videos` folder first.

## Additional options

| Option | Default | Meaning |
|---|---|---|
| `--frames` | 29 | Frames per word. Short words are padded, long ones trimmed |
| `--batch` | 10 | Videos processed together |

## Original whole-video output

One folder per video. `data_29f.pkl` holds the DataFrame:

| video | word | start | end | real_frames | frames |
|---|---|---|---|---|---|
| name.mp4 | people | 4.45 | 4.90 | 12 | tensor 29 × 96 × 96 |

The values above are examples.

```python
import pandas as pd
df = pd.read_pickle("output/VIDEO_NAME/data_29f.pkl")
```

Only open `.pkl` files you made yourself or trust.

## Notes

- The original whole-video workflow requires unique video file names. Preprocessing supports matching names in different folders.
- The first run downloads several models and takes a while.
- Running again skips finished videos.
