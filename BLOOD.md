# Blood entry point

The experimental `blood/launcher.blood` selects input and output paths, builds the pipeline command, forwards extra options, and returns the worker's exit status. Python still handles Whisper, MFA, TalkNet, MediaPipe, export, and resume.

The Blood source has not been compiled or run here. Blood is pre-alpha and its syntax can change. The Python entry point remains available.

## Ubuntu or WSL

Follow the local setup in [README.md](README.md) to create `.venv` and install the Python requirements. Install the Linux Blood compiler following the [official instructions](https://github.com/anomalyco/blood#readme). Keep its standard library with the compiler and install the supported Clang version.

From the repository root in the VS Code terminal, run

```bash
bash run_blood.sh
```

The default input is `data/videos` and the default output is `output`. To choose paths and options, run

```bash
bash run_blood.sh /path/to/videos /path/to/output --parts 2 --workers 2
```

The default speech backend is OpenAI Whisper. To use faster-whisper, install it in the same environment with a compatible PyAV version, then pass `--asr-backend faster-whisper` after the paths. The runner exposes CUDA libraries from the Python environment when present.

Results go to `output/preprocessed/` by default. Keep input paths, settings, and saved output unchanged to reuse matching completed videos. Use `python lip_pipeline.py` with the README options to run the Python entry point directly.
