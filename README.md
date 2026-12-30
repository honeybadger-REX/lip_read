# 👄 lip_read

Turn talking videos into a word-level lip-reading dataset. Each CSV row points to one NumPy frame sequence and includes its word, timestamps, real-frame count, and video ID.

> **Version 3.0 · Experimental Kaggle workflow**  
> The extraction engine is still the 2.3 pipeline. Version 3 adds a Kaggle workflow for Google Drive folders, GPU extraction, and per-video Drive backup. It has not yet been confirmed end to end on the project owner's folders.

## Why version 3?

Version 2.3 added efficient NumPy + CSV output, resume checks, optional model reuse, crop choices, and per-video completion records. Version 3 changes how a run is set up and where its data lives:

- Kaggle can read videos from a shared Google Drive folder and back up completed results to another Drive folder.
- Videos and temporary work stay in Kaggle's local workspace during extraction; each completed video is copied to Drive as it finishes.
- Completed Drive output is restored at the next run, so matching finished videos can be skipped.
- Kaggle settings expose part count, worker count, and faster-whisper batch size for GPU tuning.
- The 29-frame output and CSV format remain compatible with version 2.3.

This is a major version because the supported run and storage workflow changed. It does not mean a new lip-reading model or a proven speedup on every GPU. The Kaggle workflow is experimental until tested on real folders.

## Quick start: Kaggle + Google Drive

Use the companion notebook: [Kaggle_LipRead_GDrive_Pipeline.ipynb](notebooks/Kaggle_LipRead_GDrive_Pipeline.ipynb).

1. Create a Kaggle notebook, turn **Internet** on, and select a GPU accelerator.
2. Add the Kaggle secret **GDRIVE_TOKEN_JSON** using an rclone Google Drive OAuth token. The signed-in Google account must access the source folder and be allowed to add files to the destination. Keep the token out of notebook cells.
3. In the notebook settings cell, paste the source and destination Google Drive folder links as quoted URL strings.
4. Run the notebook cells from top to bottom. Change **PARTS**, **PART_WORKERS**, or **ASR_BATCH_SIZE** there if needed. If GPU memory runs out, lower **ASR_BATCH_SIZE** first.

The notebook copies source videos to /kaggle/working/lip_videos, runs extraction on the Kaggle GPU, and keeps a local copy under /kaggle/working/lip_read_output/preprocessed. It backs up finished video folders and CSV metadata to the selected Drive destination. Kaggle's copy is retained with **Save Version**; Google Drive is the persistent copy across sessions.

## Output

~~~text
preprocessed/
├── dataset.csv
├── progress.csv
├── frames/<video_id>/
│   ├── word_000000.npy
│   ├── ...
│   ├── index.csv
│   └── manifest.json
└── .completed/<video_id>.json
~~~

Each NumPy file stores a grayscale array shaped **[29, 96, 96]** in the default mouth-crop mode. dataset.csv uses relative frame_path values and columns frame_path, start, end, label, real_frames, and video_id.

~~~python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("/kaggle/working/lip_read_output/preprocessed")
df = pd.read_csv(root / "dataset.csv")
frames = np.load(root / df.iloc[0]["frame_path"], allow_pickle=False)
print(df.head(), frames.shape)
~~~

Keep dataset.csv and the frames directory together when moving the dataset. Only open pickle files you created or trust.

## What the extraction does

1. Extracts audio for Whisper transcription and MFA word alignment.
2. Uses TalkNet to find the speaking face and MediaPipe to crop the mouth.
3. Makes one frame sequence per word. Short words use real nearby frames where possible; long words are sampled evenly across the word.
4. Writes a video's frame data and CSV metadata after that video finishes.

The default target is 29 frames per word. Other crop modes can save a face crop or full grayscale frames. See **python lip_pipeline.py --help** for command-line options.

## Version 2.3 compared with version 3

| Area | Version 2.3 | Version 3 |
| --- | --- | --- |
| Main change | Pipeline output and resume improvements | Kaggle + Google Drive run and backup workflow |
| Input setup | Local folder, Colab Drive, or Kaggle input dataset | Shared Drive folder copied into Kaggle workspace |
| Persistent output | Pipeline Drive sync or Kaggle Output | Kaggle workspace plus per-video backup to another Drive folder |
| Resume | Reuse matching completed local or Drive results | Restore prior Drive output, then resume matching completed videos |
| Frame data | 29-frame NumPy arrays and CSV | Same format for training compatibility |

## Run locally

Use Linux or WSL with an NVIDIA GPU and git, ffmpeg, wget, and bzip2 installed.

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

## Models and tools

- [Whisper](https://github.com/openai/whisper) — speech transcription
- [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) — word timestamps
- [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD) — speaking-face detection
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) — mouth landmarks and crop

## Troubleshooting

- **No GPU detected:** enable a Kaggle GPU accelerator and restart the session.
- **CUDA out of memory:** lower **ASR_BATCH_SIZE**; also try fewer **PART_WORKERS**.
- **No videos found:** check the source Drive folder link and its sharing permissions.
- **Drive backup fails:** check destination upload permissions and that the Kaggle secret is attached.
- **Session stopped:** rerun the notebook with the same folders and settings; it restores completed Drive output first.
