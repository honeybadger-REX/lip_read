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
