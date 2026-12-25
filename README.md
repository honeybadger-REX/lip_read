# lip_read

Turns talking videos into a lip reading dataset: word, times and lip frames.

```mermaid
flowchart LR
    A[🎬 Videos] --> B[🟦 Whisper<br/>words + times]
    B --> C[🟨 MFA<br/>better times]
    C --> D[🟥 TalkNet<br/>speaking face]
    D --> E[🟩 MediaPipe<br/>lip crop]
    E --> F[💾 DataFrame<br/>of tensors]
```

## Example video

[Watch the example video](examples/download.mp4). To use it as input, copy it into the videos folder from the repository root.

```bash
mkdir -p videos
cp examples/download.mp4 videos/
```

You need an **NVIDIA GPU** and Linux (Colab, Ubuntu, or WSL on Windows).

## Google Colab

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

## VS Code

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

## Options

| Option | Default | Meaning |
|---|---|---|
| `--frames` | 29 | Frames per word. Short words are padded, long ones trimmed |
| `--batch` | 10 | Videos processed together |

## Output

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

- Video file names must be unique.
- The first run downloads several models and takes a while.
- Running again skips finished videos.
