#!/usr/bin/env python3
"""Run lip_read on Kaggle with Google Drive input and per-video Drive output."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def folder_id(url: str) -> str:
    match = re.search(r"/folders/([A-Za-z0-9_-]+)", url)
    if match:
        return match.group(1)
    value = parse_qs(urlparse(url).query).get("id", [None])[0]
    if value:
        return value
    raise ValueError("Use a Google Drive folder URL.")


def run(args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract lip frames from Drive videos on a Kaggle GPU and save results to Drive.")
    parser.add_argument("--source-url", required=True, help="Google Drive folder containing videos")
    parser.add_argument("--destination-url", required=True, help="Google Drive folder for output")
    parser.add_argument("--secret-name", default="GDRIVE_TOKEN_JSON", help="Kaggle Secret name")
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--asr-batch-size", type=int, default=4)
    parser.add_argument("--keep-local", action="store_true", help="Keep Kaggle scratch files after a successful run")
    args = parser.parse_args()

    if not Path("/kaggle").is_dir():
        raise RuntimeError("Run this script in a Kaggle notebook with Internet enabled and a GPU selected.")

    if shutil.which("rclone") is None or shutil.which("ffmpeg") is None:
        run(["apt-get", "-qq", "update"])
        run(["apt-get", "-qq", "install", "-y", "rclone", "ffmpeg"])

    repo = Path(__file__).resolve().parent
    run([sys.executable, "-m", "pip", "install", "-q", "-r", repo / "requirements.txt"])
    run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"])

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator, then rerun.")
    print("GPU:", torch.cuda.get_device_name(0))

    from kaggle_secrets import UserSecretsClient
    token_text = UserSecretsClient().get_secret(args.secret_name)
    try:
        token = json.loads(token_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Kaggle Secret {args.secret_name!r} must contain the full rclone Google OAuth token JSON object."
        ) from exc
    if not isinstance(token, dict):
        raise ValueError(
            f"Kaggle Secret {args.secret_name!r} is not a JSON object. Paste the complete rclone OAuth token JSON."
        )
    if not token.get("refresh_token"):
        raise ValueError(
            f"Kaggle Secret {args.secret_name!r} must contain a non-empty refresh_token. "
            "Store the complete rclone OAuth token JSON, not a single token value."
        )

    source_id = folder_id(args.source_url)
    destination_id = folder_id(args.destination_url)
    config = Path("/kaggle/working/rclone.conf")
    token_json = json.dumps(token, separators=(",", ":"))
    config.write_text(
        f"[lip_source]\ntype = drive\nscope = drive\nroot_folder_id = {source_id}\ntoken = {token_json}\n\n"
        f"[lip_result]\ntype = drive\nscope = drive\nroot_folder_id = {destination_id}\ntoken = {token_json}\n",
        encoding="utf-8",
    )
    config.chmod(0o600)

    def rclone(*items, check=True):
        return subprocess.run(["rclone", "--config", str(config), *map(str, items)], check=check)

    video_dir = Path("/kaggle/working/lip_videos")
    output_dir = Path("/kaggle/working/lip_read_output")
    local_data = output_dir / "preprocessed"
    video_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pull videos from Drive. Exclude prior output if source and destination are the same folder.
    rclone("copy", "lip_source:", video_dir, "--transfers", "8", "--checkers", "16", "--exclude", "preprocessed/**", "--progress")
    extensions = {".mp4", ".mkv", ".webm", ".mov"}
    videos = [p for p in video_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions]
    if not videos:
        raise FileNotFoundError("No supported videos found in the Drive source folder.")
    print("Videos downloaded from Drive:", len(videos))

    # Restore previous results for resume.
    remote = subprocess.run(["rclone", "--config", str(config), "lsf", "lip_result:preprocessed"], capture_output=True, text=True)
    if remote.returncode == 0:
        local_data.mkdir(parents=True, exist_ok=True)
        rclone("copy", "lip_result:preprocessed", local_data, "--transfers", "8", "--checkers", "16")
        print("Restored prior Drive output.")

    marker_dir = local_data / ".completed"
    synced = {p.stem for p in marker_dir.glob("*.json")} if marker_dir.exists() else set()
    stop = threading.Event()
    mirror_error = {"value": None}

    def upload_finished():
        if not marker_dir.exists():
            return
        changed = False
        for marker in sorted(marker_dir.glob("*.json")):
            video_id = marker.stem
            if video_id in synced:
                continue
            frame_dir = local_data / "frames" / video_id
            index = frame_dir / "index.csv"
            if not index.is_file() or not (frame_dir / "manifest.json").is_file():
                continue
            with index.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            if any(not (local_data / row["frame_path"]).is_file() for row in rows):
                continue
            rclone("copy", frame_dir, f"lip_result:preprocessed/frames/{video_id}", "--transfers", "8", "--checkers", "16", "--retries", "3")
            rclone("mkdir", "lip_result:preprocessed/.completed")
            rclone("copyto", marker, f"lip_result:preprocessed/.completed/{marker.name}", "--retries", "3")
            synced.add(video_id)
            changed = True
            print("Backed up completed video:", video_id)
        all_ids = {p.stem for p in marker_dir.glob("*.json")}
        if all_ids.issubset(synced):
            for name in ("dataset.csv", "progress.csv"):
                path = local_data / name
                if path.is_file() and (changed or stop.is_set()):
                    rclone("copyto", path, f"lip_result:preprocessed/{name}", "--retries", "3")

    def mirror_loop():
        while not stop.wait(15):
            try:
                upload_finished()
                mirror_error["value"] = None
            except Exception as exc:
                mirror_error["value"] = exc
                print("Drive backup will retry:", exc)
        try:
            upload_finished()
        except Exception as exc:
            mirror_error["value"] = exc

    pipeline = [
        sys.executable, "-u", str(repo / "lip_pipeline.py"),
        str(video_dir), str(output_dir), "--preprocess",
        "--parts", str(args.parts), "--workers", str(args.workers),
        "--mfa-batch-size", "1", "--log-every", "1", "--output-style", "small",
        "--reuse-models", "--asr-backend", "faster-whisper", "--asr-batch-size", str(args.asr_batch_size),
    ]
    env = os.environ.copy()
    env["LIP_READ_HOME"] = "/tmp/lip_read_models"
    thread = threading.Thread(target=mirror_loop, daemon=True)
    thread.start()
    process = subprocess.Popen(pipeline, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    try:
        for line in process.stdout:
            print(line, end="")
        code = process.wait()
    finally:
        stop.set()
        thread.join()

    if mirror_error["value"] is not None:
        raise RuntimeError(f"Drive backup failed: {mirror_error['value']}")
    if code:
        raise subprocess.CalledProcessError(code, pipeline)

    if not args.keep_local:
        shutil.rmtree(video_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        print("Removed Kaggle scratch files; completed data is in Google Drive.")
    print("Extraction and Drive backup finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
