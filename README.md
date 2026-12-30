# 👄 lip_read

Turn talking videos into a word-level lip-reading dataset. The pipeline saves one frame sequence per word plus a CSV with labels, times, and frame paths.

> **Version 3.0 · Experimental** — adds a ready-to-run Kaggle notebook that reads videos from Google Drive and backs up completed results to Drive. The frame extraction format stays compatible with version 2.3. This workflow has not yet been confirmed on the project owner's folders.

## Why version 3?

Version 2.3 improved extraction, output, and resume support. Version 3 adds a simpler Kaggle and Google Drive workflow:

- Read videos from a shared Drive folder.
- Process on a Kaggle GPU and copy each finished video's output to Drive.
- Restore previous output from Drive when resuming.
- Keep the same 29-frame NumPy data and CSV columns used by version 2.3.

This version number marks the new run and storage workflow, not a new lip-reading model or a guaranteed speed increase.

## Quick start: Kaggle + Google Drive

Open the [ready-to-run Kaggle notebook](notebooks/Kaggle_LipRead_GDrive_Pipeline.ipynb) and download the file. Import it into a new Kaggle notebook. **You do not need to write or paste the pipeline code.**

1. In Kaggle, enable **Internet** and select a **GPU**.
2. Open **Add-ons → Secrets → Add secret**. Name it **GDRIVE_TOKEN_JSON**, enter your rclone Google Drive OAuth token JSON as the value, and attach the secret to the notebook. This is not your Kaggle username or password. Keep the token private.
3. In the notebook's first settings cell, paste your source and destination Drive folder URLs as quoted strings. You can use the same folder for both; output will be stored in its **preprocessed/** subfolder.
4. Click **Run All**. The notebook downloads videos to Kaggle, runs extraction, and copies finished results to Drive. Kaggle also keeps its own output when you choose **Save Version**.

The first run installs dependencies and downloads model weights, so it takes longer. For GPU memory errors, lower **ASR_BATCH_SIZE** in the settings cell.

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

By default, each word's NumPy file is grayscale with shape **[29, 96, 96]**. The CSV columns are **frame_path, start, end, label, real_frames, video_id**. Keep **dataset.csv** and **frames/** together when moving the dataset.

~~~python
import numpy as np
import pandas as pd
from pathlib import Path

root = Path("/kaggle/working/lip_read_output/preprocessed")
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
# Put videos in videos/ first
python lip_pipeline.py videos output --preprocess --output-style small
~~~

## Models used

- [Whisper](https://github.com/openai/whisper) for transcription
- [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) for word timestamps
- [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD) for speaking-face detection
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) for mouth cropping
