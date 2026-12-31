# lip_read

Turn talking videos into a word-level lip-reading dataset. Each word is saved as a NumPy frame sequence and a row in a CSV.

> **Version 3.0 · Experimental.** The Kaggle launcher reads videos from Google Drive, processes them on a Kaggle GPU, and saves results back to Google Drive. The frame format stays compatible with version 2.3.

## Quick start: Google Drive → Kaggle → Google Drive

1. In Kaggle, turn **Internet** on and select a **GPU**.
2. Open **Add-ons → Secrets**. Create or select **GDRIVE_TOKEN_JSON**, then enable/attach it to **this notebook**. Set its value to the complete rclone Google OAuth token JSON object. It must include a non-empty `refresh_token`; do not enter a number, a single access token, your Kaggle password, or the JSON wrapped in extra quotes. If you see `No user secrets exist ... GDRIVE_TOKEN_JSON`, Kaggle cannot see the secret in this notebook yet.
3. Paste this single cell into Kaggle. Replace both placeholders with plain Google Drive folder URLs (no Markdown link formatting). Source and destination can be the same folder.

```bash
!git clone -q https://github.com/honeybadger-REX/lip_read.git /kaggle/working/lip_read || git -C /kaggle/working/lip_read pull -q
!python /kaggle/working/lip_read/kaggle/run.py \
  --source-url "https://drive.google.com/drive/folders/PASTE_SOURCE_FOLDER_ID?usp=sharing" \
  --destination-url "https://drive.google.com/drive/folders/PASTE_DESTINATION_FOLDER_ID?usp=sharing" \
  --secret-name GDRIVE_TOKEN_JSON --parts 4 --workers 4 --asr-batch-size 4
```

The launcher downloads videos to temporary Kaggle storage, extracts the data, then saves outputs under `preprocessed/` in the destination Drive folder. After success, Kaggle's local copies are removed; Drive keeps the results for resume. Start with one short video. If GPU memory runs out, lower `--asr-batch-size` to `2` or `1`.

## Output

```text
preprocessed/
├── dataset.csv
├── progress.csv
├── frames/<video_id>/
│   ├── word_000000.npy
│   ├── index.csv
│   └── manifest.json
└── .completed/<video_id>.json
```

Each word array is grayscale with shape `[29, 96, 96]`. CSV columns: `frame_path`, `start`, `end`, `label`, `real_frames`, `video_id`. Keep `dataset.csv` and `frames/` together.

```python
import numpy as np
import pandas as pd
from pathlib import Path

root = Path("preprocessed")
df = pd.read_csv(root / "dataset.csv")
frames = np.load(root / df.iloc[0]["frame_path"], allow_pickle=False)
print(df.head(), frames.shape)
```

## Run locally

For the experimental Blood entry point, see [BLOOD.md](BLOOD.md). The existing Python pipeline remains available.

Use Linux or WSL with an NVIDIA GPU. Install `git`, `ffmpeg`, `wget`, and `bzip2` first.

```bash
git clone https://github.com/honeybadger-REX/lip_read.git
cd lip_read
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p videos
python lip_pipeline.py videos output --preprocess --output-style small
```

## Models used

- [Whisper](https://github.com/openai/whisper) for transcription
- [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) for word timestamps
- [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD) for speaking-face detection
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) for mouth cropping
