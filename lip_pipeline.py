"""videos -> Whisper -> MFA -> TalkNet -> lip crops -> DataFrame of tensors. Colab, T4 GPU."""
import difflib, gc, io, json, os, pickle, re, shutil, subprocess, sys, tempfile, urllib.request, wave, zipfile
from pathlib import Path
import numpy as np
from lip_audio import needs_alignment_audio, prepare_audio, remove_processed_audio
from lip_export import export_frames, legacy_fingerprint, write_dataset_csv

__version__ = "2.2"

home = Path(os.environ.get("LIP_READ_HOME", Path.home() / ".lip_read"))
tools = home / "mfa_tools"
mamba = tools / "bin/micromamba"
repo = home / "TalkNet-ASD"
model_path = home / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MIN_VISIBLE, SIZE, SCALE = 0.8, 96, 1.8


def run(*cmd):
    subprocess.run([str(c) for c in cmd], check=True)


def _drive_is_mounted():
    return (Path('/content/drive') / 'MyDrive').is_dir()


def ensure_drive_mounted(*paths):
    """Check Colab's mount without invoking notebook-only APIs in a subprocess."""
    drive_root = Path('/content/drive')
    uses_drive = any(p == drive_root or drive_root in p.parents for p in map(Path, paths))
    if uses_drive and not _drive_is_mounted():
        raise RuntimeError(
            "Google Drive is not mounted. In a Colab notebook cell run:\n"
            "from google.colab import drive\ndrive.mount('/content/drive')"
        )


def kill():
    """Release unused memory owned by this Python process's CUDA allocator."""
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except RuntimeError as exc:
        print('GPU cleanup warning:', exc)


def whisper_step(videos, corpus_folder, audio_paths=None):
    todo = [v for v in videos if not (corpus_folder / v.stem / "align.json").exists()]
    if not todo:
        return
    run(sys.executable, "-m", "pip", "install", "-q", "openai-whisper")
    import torch, whisper
    model = whisper.load_model("large-v3", device="cuda")
    for video in todo:
        out = corpus_folder / video.stem
        out.mkdir(parents=True, exist_ok=True)
        wav = audio_paths[video] if audio_paths and video in audio_paths else out / f"{video.stem}.wav"
        if not (audio_paths and video in audio_paths):
            run("ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", wav)
        result = model.transcribe(str(wav), language="en", word_timestamps=True,
                                  condition_on_previous_text=False)
        words = [{"word": w["word"].strip(), "start": round(float(w["start"]), 3),
                  "end": round(float(w["end"]), 3), "conf": round(float(w["probability"]), 3)}
                 for s in result["segments"] for w in s.get("words", [])]
        (out / "align.json").write_text(json.dumps({"video": video.name, "words": words}, indent=2))
        print("Whisper:", video.name, len(words), "words")
    del model
    torch.cuda.empty_cache()


def mfa(*args):
    run(mamba, "run", "-r", tools / "root", "-n", "mfa", "mfa", *args)


def mfa_step(folders, corpus_folder, audio_paths=None):
    todo = {}
    for js in [f / "align.json" for f in folders]:
        data = json.loads(js.read_text())
        if data["words"] and not any("mfa_start" in w for w in data["words"]):
            todo[js.parent.name] = data
    if not todo:
        return
    (tools / "bin").mkdir(parents=True, exist_ok=True)
    if not mamba.exists():
        subprocess.run("wget -qO- https://micro.mamba.pm/api/micromamba/linux-64/latest"
                       f" | tar -xj -C {tools} bin/micromamba", shell=True, check=True)
    if not (tools / "root/envs/mfa").exists():
        run(mamba, "create", "-y", "-q", "-r", tools / "root", "-n", "mfa",
            "-c", "conda-forge", "montreal-forced-aligner")
    for kind in ("acoustic", "dictionary"):
        mfa("model", "download", kind, "english_us_arpa")

    norm = lambda s: re.sub(r"[^a-z']", "", s.lower())
    with tempfile.TemporaryDirectory() as tmp:
        src, out, chunks = Path(tmp) / "in", Path(tmp) / "out", {}
        for stem, data in todo.items():
            words = data["words"]
            groups = [[0]]
            for i in range(1, len(words)):
                g = groups[-1]
                if words[i]["start"] - words[i-1]["end"] > 0.5 or words[i]["end"] - words[g[0]]["start"] > 15:
                    groups.append([i])
                else:
                    g.append(i)
            (src / stem).mkdir(parents=True)
            wav = audio_paths[stem] if audio_paths and stem in audio_paths else corpus_folder / stem / f"{stem}.wav"
            with wave.open(str(wav), "rb") as f:
                sr = f.getframerate()
                for n, g in enumerate(groups):
                    first = min(int(max(0, words[g[0]]["start"] - 0.2) * sr), f.getnframes())
                    f.setpos(first)
                    audio = f.readframes(max(0, int((words[g[-1]]["end"] + 0.2) * sr) - first))
                    name = f"{stem}_{n:04d}"
                    with wave.open(str(src / stem / f"{name}.wav"), "wb") as o:
                        o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr)
                        o.writeframes(audio)
                    (src / stem / f"{name}.lab").write_text(" ".join(words[i]["word"] for i in g))
                    chunks[name] = (stem, first / sr, g)
        mfa("align", src, "english_us_arpa", "english_us_arpa", out, "--clean", "--output_format", "json")

        for name, (stem, offset, idx) in chunks.items():
            res = out / stem / f"{name}.json"
            if not res.exists():
                continue
            words = todo[stem]["words"]
            entries = [e for e in json.loads(res.read_text())["tiers"]["words"]["entries"] if e[2]]
            match = difflib.SequenceMatcher(None, [norm(words[i]["word"]) for i in idx],
                                            [norm(e[2]) for e in entries], autojunk=False)
            for a, b, size in match.get_matching_blocks():
                for k in range(size):
                    s, e, _ = entries[b + k]
                    words[idx[a + k]].update(mfa_start=round(s + offset, 3), mfa_end=round(e + offset, 3))
    for stem, data in todo.items():
        (corpus_folder / stem / "align.json").write_text(json.dumps(data, indent=2))


def setup_talknet():
    home.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scenedetect<0.7",
                    "python_speech_features", "gdown"], check=True)
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1",
                        "https://github.com/TaoRuijie/TalkNet-ASD", str(repo)], check=True)
    box = repo / "model/faceDetector/s3fd/box_utils.py"
    box.write_text(re.sub(r"np\.int\b", "int", box.read_text()))  # for new numpy
    for file_id, name in (("1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea", "pretrain_TalkSet.model"),
                          ("1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt", "model/faceDetector/s3fd/sfd_face.pth")):
        if not (repo / name).exists():
            subprocess.run(["gdown", file_id, "-O", str(repo / name)], check=True)


def speaking_faces(tracks, scores):
    """{frame at 25 fps: (score, x, y, half size)} of the speaking face."""
    best = {}
    for track, score in zip(tracks, scores):
        box = track["proc_track"]
        for i, frame in enumerate(track["track"]["frame"].tolist()):
            near = score[max(i - 2, 0):i + 3]
            if len(near) == 0:
                continue
            value = float(sum(near) / len(near))
            if value >= 0 and (frame not in best or value > best[frame][0]):
                best[frame] = (value, box["x"][i], box["y"][i], box["s"][i])
    return best


def talknet_step(folder, video):
    import cv2
    import numpy as np

    data = json.loads((folder / "align.json").read_text())
    words = data["words"] if isinstance(data, dict) else data
    kept, removed = [], []

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(video, Path(tmp) / f"clip{video.suffix}")
        subprocess.run([sys.executable, "demoTalkNet.py", "--videoName", "clip",
                        "--videoFolder", tmp], cwd=repo, check=True)
        work = Path(tmp) / "clip"
        tracks = pickle.loads((work / "pywork" / "tracks.pckl").read_bytes())
        scores = pickle.loads((work / "pywork" / "scores.pckl").read_bytes())
        faces = speaking_faces(tracks, scores)

        with zipfile.ZipFile(folder / "faces.npz", "w", zipfile.ZIP_DEFLATED) as npz:
            for word in words:
                start = word.get("mfa_start", word["start"])
                end = word.get("mfa_end", word["end"])
                wanted = range(int(start * 25), int(end * 25) + 1)
                good = [f for f in wanted if f in faces]
                if not good or len(good) / len(wanted) < MIN_VISIBLE:
                    removed.append(word)
                    continue
                crops = []
                for frame in good:
                    img = cv2.imread(str(work / "pyframes" / f"{frame + 1:06d}.jpg"),
                                     cv2.IMREAD_GRAYSCALE)
                    _, x, y, half = faces[frame]
                    half = int(half * 1.3)
                    img = np.pad(img, half, constant_values=110)
                    x0, y0 = max(0, int(x)), max(0, int(y))
                    crops.append(cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], (224, 224)))
                clip = f"word_{len(kept):05d}"
                buffer = io.BytesIO()
                np.save(buffer, np.stack(crops))
                npz.writestr(f"{clip}.npy", buffer.getvalue())
                kept.append({**word, "frames": good, "clip": clip})

    for name, content in (("align_clean.json", kept), ("removed.json", removed)):
        (folder / name).write_text(json.dumps({"video": video.name, "words": content}, indent=2))
    print(f"{folder.name}: kept {len(kept)} words, removed {len(removed)}")


def lip_points(detector, mp, frame):
    """Centre x, centre y and width of the mouth, or None."""
    rgb = np.ascontiguousarray(np.stack([frame] * 3, axis=-1))
    faces = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).face_landmarks
    if not faces:
        return None
    h, w = frame.shape
    face = min(faces, key=lambda f: abs(f[1].x - 0.5) + abs(f[1].y - 0.5))  # most central
    p = np.array([(face[i].x * w, face[i].y * h) for i in (61, 291, 0, 17)])
    cx, cy = p.mean(axis=0)
    return cx, cy, np.linalg.norm(p[0] - p[1])


def crop_word(frames, points):
    """One box size for the whole word; the box centre is smoothed to stop jitter."""
    import cv2
    good = [i for i, p in enumerate(points) if p is not None]
    if len(good) < 0.8 * len(frames):
        return None, None
    values = np.array([points[i] for i in good])
    side = max(2, int(np.median(values[:, 2]) * SCALE))
    xs, ys = [np.interp(np.arange(len(frames)), good, values[:, c]) for c in (0, 1)]
    xs, ys = [np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, mode="valid")
              for v in (xs, ys)]
    crops, boxes = [], []
    for frame, x, y in zip(frames, xs, ys):
        x0, y0 = int(round(x - side / 2)), int(round(y - side / 2))
        padded = np.pad(frame, side, mode="edge")
        px, py = max(0, x0 + side), max(0, y0 + side)
        crops.append(cv2.resize(padded[py:py + side, px:px + side], (SIZE, SIZE)))
        boxes.append((x0, y0, side))
    return np.stack(crops).astype(np.uint8), boxes


def fit_frames(clip, n):
    """Exactly n frames: trim from the middle if longer, pad with black at the end if shorter."""
    real = min(len(clip), n)
    start = (len(clip) - real) // 2
    out = np.zeros((n, *clip.shape[1:]), dtype=np.uint8)
    out[:real] = clip[start:start + real]
    return out, real


class LipPipeline:
    def __init__(self, input_folder, output_folder, frames_per_word=29, batch_size=10):
        self.input = Path(input_folder)
        self.output = Path(output_folder)
        self.frames = frames_per_word
        self.batch_size = batch_size

    def find_videos(self, allow_duplicate_stems=False):
        if not self.input.is_dir():
            raise FileNotFoundError(f"Input folder not found: {self.input}")
        videos = sorted(p for p in self.input.rglob("*")
                        if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"})
        if not allow_duplicate_stems and len({v.stem for v in videos}) != len(videos):
            raise ValueError("Two videos have the same name. Rename one.")
        return videos

    def crop_step(self, folder):
        """Lip crops for every kept word, saved as mouth.npz."""
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not model_path.exists():
            urllib.request.urlretrieve(MODEL_URL, model_path)
        detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)), num_faces=2))
        data = json.loads((folder / "align_clean.json").read_text())
        kept = []
        with np.load(folder / "faces.npz") as faces, \
             zipfile.ZipFile(folder / "mouth.npz", "w", zipfile.ZIP_DEFLATED) as out:
            for word in data["words"]:
                frames = faces[word["clip"]]
                crops, _ = crop_word(frames, [lip_points(detector, mp, f) for f in frames])
                if crops is None:
                    continue
                buffer = io.BytesIO()
                np.save(buffer, crops)
                out.writestr(f"{word['clip']}.npy", buffer.getvalue())
                kept.append(word)
        detector.close()
        (folder / "mouth.json").write_text(
            json.dumps({"video": data["video"], "words": kept}, indent=2))

    def build_table(self, folder):
        """DataFrame: one row per word, with its frames as a tensor."""
        import pandas as pd
        import torch
        data = json.loads((folder / "mouth.json").read_text())
        rows = []
        with np.load(folder / "mouth.npz") as mouths:
            for w in data["words"]:
                clip, real = fit_frames(mouths[w["clip"]], self.frames)
                rows.append({"video": data["video"],
                             "word": re.sub(r"[^a-z']", "", w["word"].lower()),
                             "start": w.get("mfa_start", w["start"]),
                             "end": w.get("mfa_end", w["end"]),
                             "real_frames": real,
                             "frames": torch.from_numpy(clip)})
        table = pd.DataFrame(rows)
        table.to_pickle(folder / f"data_{self.frames}f.pkl")
        print(f"{folder.name}: {len(table)} words saved")

    def run(self):
        ensure_drive_mounted(self.input, self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        videos = [v for v in self.find_videos()
                  if not (self.output / v.stem / f"data_{self.frames}f.pkl").exists()]
        print("Videos to do:", len(videos))
        if not videos:
            return
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe"], check=True)
        setup_talknet()

        for i in range(0, len(videos), self.batch_size):
            batch = videos[i:i + self.batch_size]
            print(f"--- Batch {i // self.batch_size + 1}: {len(batch)} videos ---")
            audio = {v: prepare_audio(v, self.output / 'audio', self.output / 'audio_metadata', v.stem)
                     for v in batch if needs_alignment_audio(self.output / v.stem / 'align.json')}
            whisper_step(batch, self.output, audio_paths=audio)
            mfa_step([self.output / v.stem for v in batch], self.output,
                     audio_paths={v.stem: path for v, path in audio.items()})
            for video, path in audio.items():
                remove_processed_audio(path, self.output / 'audio_metadata', video.stem)
            for video in batch:
                folder = self.output / video.stem
                try:
                    if not (folder / "align_clean.json").exists():
                        talknet_step(folder, video)
                    if not (folder / "mouth.json").exists():
                        self.crop_step(folder)
                    self.build_table(folder)
                    import pandas as pd
                    data_path = folder / f'data_{self.frames}f.pkl'
                    export_frames(pd.read_pickle(data_path), self.output, video.stem,
                                  legacy_fingerprint(data_path, self.frames))
                except Exception as e:
                    print(video.name, "failed:", e)
                finally:
                    kill()
            if (self.output / 'frames').is_dir():
                write_dataset_csv(self.output)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Make a lip reading dataset from videos.")
    parser.add_argument("--version", action="version", version=f"lip_read {__version__}")
    parser.add_argument("input", help="folder with videos")
    parser.add_argument("output", help="folder to store the results")
    parser.add_argument("--frames", type=int, default=29, help="frames per word")
    parser.add_argument("--batch", type=int, default=10, help="videos per batch")
    parser.add_argument("--preprocess", action="store_true", help="use timestamp-based splitting")
    parser.add_argument("--parts", type=int, default=4, help="requested parts per video")
    parser.add_argument("--workers", type=int, default=4, help="parallel part workers")
    parser.add_argument("--log-every", type=int, default=3, help="save CSV after this many videos")
    parser.add_argument("--no-combine", action="store_true", help="skip the combined dataset file")
    parser.add_argument("--keep-work", action="store_true", help="keep staging files after ZIP verification")
    parser.add_argument("--transcribe-chunk-seconds", type=int, default=0,
                        help="split audio into fixed windows before Whisper; 0 keeps whole-video transcription")
    parser.add_argument("--transcribe-overlap", type=float, default=2,
                        help="seconds of context on each side of a transcription window")
    args = parser.parse_args()
    if min(args.frames, args.batch, args.parts, args.workers, args.log_every) < 1:
        parser.error("frames, batch, parts, workers and log-every must be positive")
    if args.transcribe_chunk_seconds < 0 or args.transcribe_overlap < 0:
        parser.error("transcription chunk seconds and overlap cannot be negative")
    if args.transcribe_chunk_seconds and args.transcribe_overlap * 2 >= args.transcribe_chunk_seconds:
        parser.error("transcription overlap must be less than half the chunk length")
    if args.transcribe_chunk_seconds and not args.preprocess:
        parser.error("transcription chunks require --preprocess")
    pipeline = LipPipeline(args.input, args.output, args.frames, args.batch)
    if args.preprocess:
        from lip_preprocess import run_preprocessed
        failures = run_preprocessed(sys.modules[__name__], pipeline, parts=args.parts,
                                    workers=args.workers, log_every=args.log_every,
                                    combine=not args.no_combine, keep_work=args.keep_work,
                                    transcribe_chunk_seconds=args.transcribe_chunk_seconds,
                                    transcribe_overlap=args.transcribe_overlap)
        if failures:
            raise SystemExit(1)
    else:
        try:
            pipeline.run()
        finally:
            kill()


if __name__ == "__main__":
    main()
