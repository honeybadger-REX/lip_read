# lip_read

Turn talking videos into a word-level lip-reading dataset. Each word gets a NumPy frame sequence and a row in a CSV with its label and timestamps.

> **Version 3.0 · Experimental** — adds a short Kaggle launcher for Google Drive input and Google Drive output. The frame format stays compatible with version 2.3. The Drive workflow has not yet been confirmed end to end on the project owner's folders.

## Why version 3?

Version 2.3 improved extraction, output, and resume support. Version 3 adds a simpler Kaggle workflow: read videos from Drive, process them on a Kaggle GPU, back up each finished video to Drive, and restore prior Drive results when resuming. Kaggle is temporary scratch; after a successful run, the launcher removes its local video and output folders. The 29-frame data format is unchanged.

## Quick start: Google Drive → Kaggle GPU → Google Drive

1. In Kaggle, turn **Internet** on and select a **GPU**.
2. Under **Add-ons → Secrets → Add secret**, create and attach **GDRIVE_TOKEN_JSON**. Its value must be rclone's Google OAuth token JSON, not your Kaggle password.
3. Paste this one cell into a Kaggle notebook. Replace the two folder URLs if needed, then run it. You do not need to paste the pipeline code.

~~~python
from pathlib import Path
import subprocess
import sys

repo = Path("/kaggle/working/lip_read")
if repo.exists():
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/honeybadger-REX/lip_read.git", str(repo)], check=True)

subprocess.run([
    sys.executable, str(repo / "kaggle_drive_run.py"),
    "--source-url", "https://drive.google.com/drive/folders/PASTE_SOURCE_FOLDER_ID?usp=sharing",
    "--destination-url", "https://drive.google.com/drive/folders/PASTE_DESTINATION_FOLDER_ID?usp=sharing",
    "--secret-name", "GDRIVE_TOKEN_JSON",
    "--parts", "4", "--workers", "4", "--asr-batch-size", "4",
], check=True)
~~~

The launcher downloads videos from the source Drive folder, runs extraction on Kaggle, and copies each completed video's results into **preprocessed/** in the destination Drive folder. If both URLs point to the same folder, results go into that folder's **preprocessed/** subfolder. Kaggle files are temporary and removed after a successful run; Drive keeps the output for resume.

For a quick test, use a source folder with one short video. The first run installs dependencies and downloads models. If the GPU runs out of memory, change **--asr-batch-size** from **4** to **2** or **1**.

## Output

~~~text
preprocessed/
├── dataset.csv
├── progress.csv
├── frames/<video_id>/
│   ├── word_000000.npy
│   ├── index.csv
│   └── manifest.json
└── .completed/<video_id>.json
~~~

By default, each word array is grayscale with shape **[29, 96, 96]**. The CSV columns are **frame_path, start, end, label, real_frames, video_id**. Keep **dataset.csv** and **frames/** together when moving the dataset.

~~~python
import numpy as np
import pandas as pd
from pathlib import Path

root = Path("preprocessed")
df = pd.read_csv(root / "dataset.csv")
frames = np.load(root / df.iloc[0]["frame_path"], allow_pickle=False)
print(df.head(), frames.shape)
~~~

## Run locally

Use Linux or WSL with an NVIDIA GPU. Install git, ffmpeg, wget, and bzip2 first.

~~~bash
git clone https://github.com/honeybadger-REX/lip_read.git
cd lip_read
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p videos
python lip_pipeline.py videos output --preprocess --output-style small
~~~

## Models used

- [Whisper](https://github.com/openai/whisper) for transcription
- [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) for word timestamps
- [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD) for speaking-face detection
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) for mouth cropping
