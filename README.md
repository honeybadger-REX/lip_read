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

## Version 2 plan — divide and conquer

Use the word timestamps in the alignment JSON to divide a long video into smaller chunks, process the chunks, and merge the results in time order.

1. **Divide** — Read each word's `start` and `end` times from JSON. Group nearby words into manageable chunks, preferably cutting at pauses between words. Keep the original timestamps and each chunk's time offset.
2. **Process** — Extract the frames for each chunk and match them to the word intervals. Crop the mouth in each frame, then stack the frames for each word in chronological order into a tensor of shape `[T, 96, 96]`.
3. **Merge** — Combine the word records from the chunks using their original word order and timestamps. If chunks overlap, use stable word IDs to remove duplicates. Apply the configured padding or trimming when writing the final tensors.

This is the planned version 2 workflow. The current version may still process a whole video at a time.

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
