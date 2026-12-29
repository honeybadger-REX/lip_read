"""videos -> Whisper -> MFA -> TalkNet -> lip crops -> DataFrame of tensors. Colab, T4 GPU."""
import difflib, gc, io, json, os, pickle, re, shutil, subprocess, sys, tempfile, urllib.request, wave, zipfile
from collections import OrderedDict
from pathlib import Path
import numpy as np
from lip_audio import needs_alignment_audio, prepare_audio, remove_processed_audio
from lip_drive import sync_video_to_drive, update_drive_dataset_csv
from lip_export import export_frames, legacy_fingerprint, write_dataset_csv
from lip_models import WhisperSession

__version__ = "2.3"

home = Path(os.environ.get("LIP_READ_HOME", Path.home() / ".lip_read"))
tools = home / "mfa_tools"
mamba = tools / "bin/micromamba"
repo = home / "TalkNet-ASD"
model_path = home / "face_landmarker.task"
_mfa_models_ready = False
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MIN_VISIBLE, SIZE, FACE_SIZE, SCALE = 0.8, 96, 224, 1.8
CROP_MODES = ("mouth", "face", "full")


def _expected_frame_shape(crop_mode):
    if crop_mode == "mouth":
        return (SIZE, SIZE)
    if crop_mode == "face":
        return (FACE_SIZE, FACE_SIZE)
    if crop_mode == "full":
        return None
    raise ValueError(f"Invalid crop_mode: {crop_mode!r}. Expected one of {CROP_MODES}")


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


def whisper_step(videos, corpus_folder, audio_paths=None, session=None):
    todo = [v for v in videos if not (corpus_folder / v.stem / "align.json").exists()]
    if not todo:
        return
    import importlib.util
    if (session is None or session.backend == 'openai') and importlib.util.find_spec('whisper') is None:
        run(sys.executable, '-m', 'pip', 'install', '-q', 'openai-whisper')
    session = session or WhisperSession()
    try:
        with session.use() as model:
            for video in todo:
                out = corpus_folder / video.stem
                out.mkdir(parents=True, exist_ok=True)
                wav = audio_paths[video] if audio_paths and video in audio_paths else out / f"{video.stem}.wav"
                if not (audio_paths and video in audio_paths):
                    run("ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", wav)
                result = model.transcribe(wav)
                words = [{"word": w["word"].strip(), "start": round(float(w["start"]), 3),
                          "end": round(float(w["end"]), 3), "conf": round(float(w["probability"]), 3)}
                         for s in result["segments"] for w in s.get("words", [])]
                (out / "align.json").write_text(json.dumps({"video": video.name, "words": words}, indent=2))
                print("Whisper:", video.name, len(words), "words")
    finally:
        kill()


def mfa(*args):
    run(mamba, "run", "-r", tools / "root", "-n", "mfa", "mfa", *args)


def mfa_step(folders, corpus_folder, audio_paths=None):
    global _mfa_models_ready
    todo = {}
    for i, js in enumerate(f / 'align.json' for f in folders):
        data = json.loads(js.read_text())
        if data["words"] and not any("mfa_start" in w for w in data["words"]):
            folder = js.parent
            wav = ((audio_paths or {}).get(folder) or (audio_paths or {}).get(folder.name)
                   or folder / f'{folder.name}.wav')
            # Temporary corpus IDs stay unique even when videos share a filename.
            todo[f'v{i:06d}'] = (js, data, wav)
    if not todo:
        return
    (tools / "bin").mkdir(parents=True, exist_ok=True)
    if not mamba.exists():
        subprocess.run("wget -qO- https://micro.mamba.pm/api/micromamba/linux-64/latest"
                       f" | tar -xj -C {tools} bin/micromamba", shell=True, check=True)
    if not (tools / "root/envs/mfa").exists():
        run(mamba, "create", "-y", "-q", "-r", tools / "root", "-n", "mfa",
            "-c", "conda-forge", "montreal-forced-aligner")
    if not _mfa_models_ready:
        for kind in ("acoustic", "dictionary"):
            mfa("model", "download", kind, "english_us_arpa")
        _mfa_models_ready = True

    norm = lambda s: re.sub(r"[^a-z']", "", s.lower())
    with tempfile.TemporaryDirectory() as tmp:
        src, out, chunks = Path(tmp) / "in", Path(tmp) / "out", {}
        for stem, (js, data, wav) in todo.items():
            words = data["words"]
            groups = [[0]]
            for i in range(1, len(words)):
                g = groups[-1]
                if words[i]["start"] - words[i-1]["end"] > 0.5 or words[i]["end"] - words[g[0]]["start"] > 15:
                    groups.append([i])
                else:
                    g.append(i)
            (src / stem).mkdir(parents=True)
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
            words = todo[stem][1]['words']
            entries = [e for e in json.loads(res.read_text())["tiers"]["words"]["entries"] if e[2]]
            match = difflib.SequenceMatcher(None, [norm(words[i]["word"]) for i in idx],
                                            [norm(e[2]) for e in entries], autojunk=False)
            for a, b, size in match.get_matching_blocks():
                for k in range(size):
                    s, e, _ = entries[b + k]
                    words[idx[a + k]].update(mfa_start=round(s + offset, 3), mfa_end=round(e + offset, 3))
    for js, data, _ in todo.values():
        js.write_text(json.dumps(data, indent=2))


def setup_talknet():
    import importlib.util
    home.mkdir(parents=True, exist_ok=True)
    needed = [("scenedetect", "scenedetect<0.7"),
              ("python_speech_features", "python_speech_features"),
              ("gdown", "gdown")]
    missing = [pkg for mod, pkg in needed if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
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


def expand_word_frames(good, target_frames, min_frame, max_frame):
    """Expand a short word symmetrically with real neighboring frame indices.

    Keeps the word centered when enough real frames exist on both sides; borrows
    from the opposite side near video boundaries. Returns (selected, core_start, core_end)
    where core_start..core_end slice the word's own frames inside selected.
    """
    if not good or target_frames <= 0 or len(good) >= target_frames:
        return list(good), 0, len(good)
    deficit = target_frames - len(good)
    first, last = good[0], good[-1]
    avail_left = max(0, first - min_frame)
    avail_right = max(0, max_frame - last)
    take_left = min(avail_left, deficit // 2)
    take_right = min(avail_right, deficit - take_left)
    remaining = deficit - take_left - take_right
    if remaining > 0:
        extra_left = min(avail_left - take_left, remaining)
        take_left += extra_left
        remaining -= extra_left
    if remaining > 0:
        extra_right = min(avail_right - take_right, remaining)
        take_right += extra_right
    left_frames = list(range(first - take_left, first))
    right_frames = list(range(last + 1, last + 1 + take_right))
    return left_frames + list(good) + right_frames, len(left_frames), len(left_frames) + len(good)


def sample_indices(total, n):
    """Return n evenly spaced indices across 0..total-1, preserving start and end."""
    if n <= 1:
        return np.array([total // 2], dtype=int)
    return np.round(np.linspace(0, total - 1, n)).astype(int)


def talknet_step(folder, video, worker=None, target_frames=29, crop_mode="mouth"):
    import cv2
    import numpy as np

    if crop_mode not in CROP_MODES:
        raise ValueError(f"Invalid crop_mode: {crop_mode!r}. Expected one of {CROP_MODES}")

    data = json.loads((folder / "align.json").read_text())
    words = data["words"] if isinstance(data, dict) else data
    kept, removed = [], []

    with tempfile.TemporaryDirectory() as tmp:
        clip_path = Path(tmp) / f"clip{video.suffix}"
        try:
            os.symlink(Path(video).resolve(), clip_path)
        except (OSError, NotImplementedError):
            shutil.copy(video, clip_path)
        if worker is None:
            subprocess.run([sys.executable, "demoTalkNet.py", "--videoName", "clip",
                            "--videoFolder", tmp], cwd=repo, check=True)
        else:
            worker.run(tmp)
        work = Path(tmp) / "clip"
        tracks = pickle.loads((work / "pywork" / "tracks.pckl").read_bytes())
        scores = pickle.loads((work / "pywork" / "scores.pckl").read_bytes())
        faces = speaking_faces(tracks, scores)
        pyframes_dir = work / "pyframes"
        pyframe_files = sorted(pyframes_dir.glob("*.jpg"))
        min_frame = 0
        max_frame = (int(pyframe_files[-1].stem) - 1) if pyframe_files else -1

        # Cache recently decoded JPEGs so overlapping word windows don't re-decode frames.
        frame_cache = OrderedDict()

        def load_frame(frame_idx):
            if frame_idx in frame_cache:
                frame_cache.move_to_end(frame_idx)
                return frame_cache[frame_idx]
            frame_path = pyframes_dir / f"{frame_idx + 1:06d}.jpg"
            img = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                frame_cache[frame_idx] = img
                if len(frame_cache) > 128:
                    frame_cache.popitem(last=False)
            return img

        with zipfile.ZipFile(folder / "faces.npz", "w", zipfile.ZIP_STORED) as npz:
            for word in words:
                start = word.get("mfa_start", word["start"])
                end = word.get("mfa_end", word["end"])
                wanted = range(int(start * 25), int(end * 25) + 1)
                good = [f for f in wanted if f in faces]
                if not wanted or not good or len(good) / len(wanted) < MIN_VISIBLE:
                    removed.append(word)
                    continue
                if max_frame >= min_frame and len(good) < target_frames:
                    selected, core_start, core_end = expand_word_frames(
                        good, target_frames, min_frame, max_frame
                    )
                elif crop_mode != "mouth" and len(good) > target_frames:
                    # Skip decoding/resizing frames that fit_frames() would drop anyway.
                    selected = [good[i] for i in sample_indices(len(good), target_frames)]
                    core_start, core_end = 0, len(selected)
                else:
                    selected, core_start, core_end = good, 0, len(good)
                crops = []
                valid_frames = []
                for frame in selected:
                    img = load_frame(frame)
                    if img is None:
                        continue
                    if crop_mode == "full":
                        crops.append(img)
                    else:
                        if frame in faces:
                            box = faces[frame]
                        else:
                            nearest = good[0] if frame < good[0] else good[-1]
                            box = faces[nearest]
                        _, x, y, half = box
                        half = int(half * 1.3)
                        img = np.pad(img, half, constant_values=110)
                        x0, y0 = max(0, int(x)), max(0, int(y))
                        crops.append(cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], (FACE_SIZE, FACE_SIZE)))
                    valid_frames.append(frame)
                if not crops:
                    removed.append(word)
                    continue
                # Recompute core slice in case any boundary pyframe image was unreadable.
                core_set = set(good)
                core_positions = [i for i, f in enumerate(valid_frames) if f in core_set]
                core_start = core_positions[0] if core_positions else 0
                core_end = (core_positions[-1] + 1) if core_positions else len(valid_frames)
                clip = f"word_{len(kept):05d}"
                buffer = io.BytesIO()
                np.save(buffer, np.stack(crops))
                npz.writestr(f"{clip}.npy", buffer.getvalue())
                kept.append({
                    **word,
                    "frames": valid_frames,
                    "core_start": core_start,
                    "core_end": core_end,
                    "core_frames": len(core_positions),
                    "clip": clip,
                })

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


def crop_word(frames, points, core_slice=None):
    """One box size for the whole word; the box centre is smoothed to stop jitter.

    When core_slice=(start, end) is provided, visibility and box size are checked
    on the word's own frames so added neighboring context frames never drop a word.
    """
    import cv2
    good = [i for i, p in enumerate(points) if p is not None]
    if core_slice is not None:
        c0, c1 = core_slice
        core_total = max(0, c1 - c0)
        core_good = [i for i in good if c0 <= i < c1]
        if core_total == 0 or len(core_good) < MIN_VISIBLE * core_total:
            return None, None
        size_indices = core_good
    else:
        if len(good) < MIN_VISIBLE * len(frames):
            return None, None
        size_indices = good
    values = np.array([points[i] for i in good])
    side_values = np.array([points[i] for i in size_indices])
    side = max(2, int(np.median(side_values[:, 2]) * SCALE))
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
    """Return exactly n frames and the count of real (non-padded) frames.

    - Over n frames: sample n frames evenly across the whole clip (start and end kept).
    - Under n frames: center the clip and pad evenly on both sides (fallback only when
      not enough real neighboring frames were available around the word).
    - Exactly n frames: return as-is.
    """
    total = len(clip)
    if total == 0:
        return np.zeros((n, *clip.shape[1:]), dtype=np.uint8), 0
    if total > n:
        indices = sample_indices(total, n)
        return clip[indices].astype(np.uint8), n
    if total == n:
        return clip.astype(np.uint8), n
    pad_left = (n - total) // 2
    out = np.zeros((n, *clip.shape[1:]), dtype=np.uint8)
    out[pad_left:pad_left + total] = clip
    return out, total


class LipPipeline:
    def __init__(self, input_folder, output_folder, frames_per_word=29, batch_size=10, drive_dir=None,
                 crop_mode="mouth"):
        if crop_mode not in CROP_MODES:
            raise ValueError(f"Invalid crop_mode: {crop_mode!r}. Expected one of {CROP_MODES}")
        self.input = Path(input_folder)
        self.output = Path(output_folder)
        self.frames = frames_per_word
        self.batch_size = batch_size
        self.drive_dir = Path(drive_dir) if drive_dir else None
        self.crop_mode = crop_mode

    def find_videos(self, allow_duplicate_stems=False):
        if not self.input.is_dir():
            raise FileNotFoundError(f"Input folder not found: {self.input}")
        videos = sorted(p for p in self.input.rglob("*")
                        if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"})
        if not allow_duplicate_stems and len({v.stem for v in videos}) != len(videos):
            raise ValueError("Two videos have the same name. Rename one.")
        return videos

    def crop_step(self, folder):
        """Lip crops for every kept word (mouth mode), or skip MediaPipe for face/full modes."""
        data = json.loads((folder / "align_clean.json").read_text())
        if self.crop_mode != "mouth":
            # Reuse faces.npz directly in build_table() without duplicating frames or running MediaPipe.
            (folder / "mouth.json").write_text(
                json.dumps({"video": data["video"], "words": data["words"], "crop_mode": self.crop_mode}, indent=2))
            return
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not model_path.exists():
            urllib.request.urlretrieve(MODEL_URL, model_path)
        detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)), num_faces=2))
        kept = []
        # A frame may occur in several word intervals. Detect its landmarks once.
        landmark_cache = {}
        with np.load(folder / "faces.npz") as faces, \
             zipfile.ZipFile(folder / "mouth.npz", "w", zipfile.ZIP_STORED) as out:
            for word in data["words"]:
                frames = faces[word["clip"]]
                points = []
                for index, frame in zip(word['frames'], frames):
                    if index not in landmark_cache:
                        landmark_cache[index] = lip_points(detector, mp, frame)
                    points.append(landmark_cache[index])
                core_slice = None
                if "core_start" in word and "core_end" in word:
                    core_slice = (word["core_start"], word["core_end"])
                crops, _ = crop_word(frames, points, core_slice=core_slice)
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
        source_npz = "mouth.npz" if self.crop_mode == "mouth" else "faces.npz"
        with np.load(folder / source_npz) as mouths:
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
        check_paths = [self.input, self.output] + ([self.drive_dir] if self.drive_dir else [])
        ensure_drive_mounted(*check_paths)
        self.output.mkdir(parents=True, exist_ok=True)
        videos = [v for v in self.find_videos()
                  if not (self.output / v.stem / f"data_{self.frames}f.pkl").exists()]
        print("Videos to do:", len(videos))
        if not videos:
            return
        if self.crop_mode == "mouth":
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
                        talknet_step(folder, video, target_frames=self.frames, crop_mode=self.crop_mode)
                    if not (folder / "mouth.json").exists():
                        self.crop_step(folder)
                    self.build_table(folder)
                    import pandas as pd
                    data_path = folder / f'data_{self.frames}f.pkl'
                    export_frames(pd.read_pickle(data_path), self.output, video.stem,
                                  legacy_fingerprint(data_path, self.frames, self.crop_mode),
                                  expected_shape=_expected_frame_shape(self.crop_mode))
                    # Only write dataset CSV / sync to Drive after all steps for this video succeed.
                    if self.drive_dir is not None:
                        sync_video_to_drive(self.output, self.drive_dir, video.stem)
                        update_drive_dataset_csv(self.drive_dir)
                    write_dataset_csv(self.output)
                except Exception as e:
                    print(video.name, "failed:", e)
                finally:
                    kill()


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
    parser.add_argument("--keep-work", action="store_true", help="keep staging files after successful export")
    parser.add_argument("--transcribe-chunk-seconds", type=int, default=0,
                        help="split audio into fixed windows before Whisper; 0 keeps whole-video transcription")
    parser.add_argument("--transcribe-overlap", type=float, default=2,
                        help="seconds of context on each side of a transcription window")
    parser.add_argument('--reuse-models', action='store_true',
                        help='reuse Whisper, TalkNet and face detector; offload to RAM between jobs')
    parser.add_argument('--asr-backend', choices=('openai', 'faster-whisper'), default='openai')
    parser.add_argument('--asr-batch-size', type=int, default=1, help='faster-whisper inference batch size')
    parser.add_argument('--mfa-batch-size', type=int, default=4, help='videos per MFA batch')
    parser.add_argument('--output-style', choices=('small', 'large'), default='large',
                        help='small writes NPY + CSV; large also writes ZIP/pickle and intermediates')
    parser.add_argument('--async-stages', action='store_true', help='overlap stages on local runs, disabled in Colab')
    parser.add_argument('--video-frames-once', action='store_true',
                        help='run TalkNet once on the whole video, then assign words to timestamp parts')
    parser.add_argument('--queue-depth', type=int, default=2, help='maximum queued batches in async mode')
    parser.add_argument('--crop-mode', choices=CROP_MODES, default='mouth',
                        help='mouth: 96x96 lip crop (default); face: 224x224 TalkNet face crop (skips MediaPipe); full: uncropped grayscale frames')
    parser.add_argument('--skip-completed', action='store_true',
                        help='skip videos that already have a complete verified export in output or --drive-dir even if speed flags or file timestamps changed')
    parser.add_argument('--drive-dir', default=None,
                        help='destination folder for completed videos (Google Drive mount in Colab, or /kaggle/working/... in Kaggle); synced after processing finishes')
    args = parser.parse_args()
    if min(args.frames, args.batch, args.parts, args.workers, args.log_every) < 1:
        parser.error("frames, batch, parts, workers and log-every must be positive")
    if args.transcribe_chunk_seconds < 0 or args.transcribe_overlap < 0:
        parser.error("transcription chunk seconds and overlap cannot be negative")
    if args.transcribe_chunk_seconds and args.transcribe_overlap * 2 >= args.transcribe_chunk_seconds:
        parser.error("transcription overlap must be less than half the chunk length")
    if args.transcribe_chunk_seconds and not args.preprocess:
        parser.error("transcription chunks require --preprocess")
    if min(args.asr_batch_size, args.mfa_batch_size, args.queue_depth) < 1:
        parser.error('batch sizes and queue depth must be positive')
    if args.asr_batch_size > 1 and args.asr_backend != 'faster-whisper':
        parser.error('--asr-batch-size > 1 requires --asr-backend faster-whisper')
    if not args.preprocess and (args.reuse_models or args.async_stages or args.video_frames_once or args.asr_backend != 'openai'
                                or args.output_style != 'large' or args.mfa_batch_size != 4):
        parser.error('fast pipeline options require --preprocess')
    pipeline = LipPipeline(args.input, args.output, args.frames, args.batch, drive_dir=args.drive_dir,
                           crop_mode=args.crop_mode)
    if args.preprocess:
        from lip_preprocess import run_preprocessed
        failures = run_preprocessed(sys.modules[__name__], pipeline, parts=args.parts,
                                    workers=args.workers, log_every=args.log_every,
                                    combine=not args.no_combine, keep_work=args.keep_work,
                                    transcribe_chunk_seconds=args.transcribe_chunk_seconds,
                                    transcribe_overlap=args.transcribe_overlap, reuse_models=args.reuse_models,
                                    asr_backend=args.asr_backend, asr_batch_size=args.asr_batch_size,
                                    mfa_batch_size=args.mfa_batch_size, output_style=args.output_style,
                                    async_stages=args.async_stages, queue_depth=args.queue_depth,
                                    video_frames_once=args.video_frames_once, drive_dir=args.drive_dir,
                                    crop_mode=args.crop_mode, skip_completed=args.skip_completed)
        if failures:
            raise SystemExit(1)
    else:
        try:
            pipeline.run()
        finally:
            kill()


if __name__ == "__main__":
    main()
