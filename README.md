# lip_read

Turn talking videos into a lip-reading dataset. Each word gets timestamps and a sequence of mouth images.

**Version 2.3 · Experimental**
Use Google Colab with a GPU, or Linux/WSL with an NVIDIA GPU.

[Example video](examples/download.mp4)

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

**4. Extract the dataset**

```python
!python /content/lip_read/lip_pipeline.py \
  /content/lip_videos \
  /content/drive/MyDrive/lip_dataset_v23 \
  --preprocess --transcribe-chunk-seconds 60 --transcribe-overlap 2 \
  --parts 4 --workers 4 --mfa-batch-size 4 --output-style small
```

The first run downloads models and can take a while. Start with a short video and make sure Drive has enough free space.

## Find and load the results

Results are in `MyDrive/lip_dataset_v23/preprocessed/`.

- `dataset.csv` contains word labels, times and relative frame paths.
- `frames/` contains one NumPy array per word.
- `progress.csv` records processing status.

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

Prepare the same videos again and rerun step 4 with the same input path, output path and settings. Keep the entire `preprocessed/` folder, including hidden checkpoints. Completed videos are skipped when the saved records match the inputs. Colab stops processing when the runtime disconnects.

## Run locally in VS Code

Use Linux or [WSL](https://learn.microsoft.com/windows/wsl/install) on Windows, with an NVIDIA GPU and working GPU drivers. In the Linux terminal, run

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

Put videos in `videos/`, then run

```bash
python lip_pipeline.py videos output --preprocess --output-style small
```

Results are in `output/preprocessed/`.

## How it works

[Whisper](https://github.com/openai/whisper) transcribes speech, [MFA](https://montreal-forced-aligner.readthedocs.io/) refines word times, [TalkNet](https://github.com/TaoRuijie/TalkNet-ASD) identifies the speaking face, and [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) helps crop the lips. The pipeline groups frames by word.