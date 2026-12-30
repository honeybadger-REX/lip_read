#!/usr/bin/env python3
"""Kaggle entrypoint for the Drive-to-Drive lip_read runner."""

from pathlib import Path
import runpy

runner = Path(__file__).resolve().parent.parent / "kaggle_drive_run.py"
try:
    runpy.run_path(str(runner), run_name="__main__")
except Exception as exc:
    if "No user secrets exist" in str(exc):
        raise SystemExit(
            "Kaggle cannot see GDRIVE_TOKEN_JSON. Open Add-ons → Secrets, enable/attach "
            "that secret for this notebook, then rerun this cell."
        ) from exc
    raise
