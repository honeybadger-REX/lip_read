"""Optional timestamp-based video splitting, processing and dataset assembly."""

import csv
import json
import math
import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def save_dataframe(path, table):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    table.to_pickle(temporary)
    os.replace(temporary, path)


def plan_parts(words, duration, count):
    """Return (start, end, first_word, past_last_word) without cutting words.

    Both Whisper and MFA intervals are protected when available. If there are
    too few safe gaps, use fewer parts. Word indices refer to the input list.
    """
    if count < 1 or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Part count and video duration must be positive')
    if not words:
        return []
    starts, ends = [], []
    for word in words:
        starts.append(min(float(word['start']), float(word.get('mfa_start', word['start']))))
        ends.append(max(float(word['end']), float(word.get('mfa_end', word['end']))))
    if any(not math.isfinite(s) or not math.isfinite(e) or s < 0 or e < s
           or e > duration + 0.1 for s, e in zip(starts, ends)):
        raise ValueError('Word timestamps fall outside the video duration')
    suffix_start = list(starts)
    for i in range(len(words) - 2, -1, -1):
        suffix_start[i] = min(suffix_start[i], suffix_start[i + 1])
    candidates, latest_end = [], 0.0
    for i in range(1, len(words)):
        latest_end = max(latest_end, ends[i - 1])
        cut = (latest_end + suffix_start[i]) / 2
        if latest_end <= suffix_start[i] and 0 < cut < duration:
            if not candidates or cut > candidates[-1][0]:
                candidates.append((cut, i))
    n = min(count, len(candidates) + 1)
    selected, cursor = [], 0
    for k in range(1, n):
        last = len(candidates) - (n - k)
        target = duration * k / n
        index = min(range(cursor, last + 1), key=lambda j: abs(candidates[j][0] - target))
        selected.append(candidates[index])
        cursor = index + 1
    cuts = [(0.0, 0), *selected, (float(duration), len(words))]
    return [(a[0], b[0], a[1], b[1]) for a, b in zip(cuts, cuts[1:])]


def relative_words(words, start, first, last):
    result = []
    for index in range(first, last):
        word = dict(words[index], word_id=index)
        for key in ('start', 'end', 'mfa_start', 'mfa_end'):
            if key in word:
                word[key] = round(float(word[key]) - start, 6)
        result.append(word)
    return result


class ProgressTracker:
    fields = ('video', 'status', 'words', 'parts', 'output', 'error', 'updated_utc')

    def __init__(self, path, every=3):
        if every < 1:
            raise ValueError('Log interval must be positive')
        self.path, self.every, self.pending = Path(path), every, 0
        self.rows = {}
        if self.path.exists():
            with self.path.open(newline='', encoding='utf-8') as f:
                self.rows = {row['video']: row for row in csv.DictReader(f)}

    def record(self, video, status, words=0, parts=0, output='', error=''):
        self.rows[video] = dict(video=video, status=status, words=words, parts=parts,
                                output=str(output), error=str(error),
                                updated_utc=datetime.now(timezone.utc).isoformat())
        self.pending += 1
        if self.pending >= self.every:
            self.save()

    def save(self):
        if not self.pending:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + '.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.rows.values())
        os.replace(temporary, self.path)
        self.pending = 0
        print('Progress saved:', self.path)


def video_duration(video):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                             '-of', 'default=noprint_wrappers=1:nokey=1', str(video)],
                            check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


def cut_video(video, destination, start, end):
    # Re-encode for accurate cuts and the 25 fps timeline used by TalkNet.
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(start), '-i', str(video),
                    '-t', str(end - start), '-vf', 'fps=25', '-c:v', 'libx264',
                    '-preset', 'fast', '-crf', '18', '-c:a', 'aac', str(destination)],
                   check=True)


def process_part(api, video, root, part_index, part, words, frames, gpu_lock):
    """Process one part with its own pipeline object and persistent results."""
    import pandas as pd

    start, end, first, last = part
    state = root / 'parts' / f'part_{part_index:03d}'
    result_path = state / 'result.pkl'
    if result_path.exists():
        return result_path
    state.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / f'part_{part_index:03d}.mp4'
        cut_video(video, clip, start, end)
        pipeline = api.LipPipeline(clip.parent, state, frames_per_word=frames, batch_size=1)
        folder = state / clip.stem
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'align.json', {'video': video.name,
                    'words': relative_words(words, start, first, last)})
        # Serialize GPU-heavy TalkNet runs. Other part work can run concurrently.
        with gpu_lock:
            api.talknet_step(folder, clip)
        pipeline.crop_step(folder)
        pipeline.build_table(folder)
        table = pd.read_pickle(folder / f'data_{frames}f.pkl')
        kept = json.loads((folder / 'mouth.json').read_text(encoding='utf-8'))['words']
        table['word_id'] = [w['word_id'] for w in kept]
        table['start'] = table['start'] + start if len(table) else []
        table['end'] = table['end'] + start if len(table) else []
        table['video'] = video.name
        table['source_path'] = str(video)
        table['part'] = part_index
        table['part_start'] = start
        table['part_end'] = end
        save_dataframe(result_path, table)
    return result_path


def preprocess_video(api, video, root, output, parts, workers, frames, gpu_lock):
    """Align the source, split at safe timestamps, process and merge parts."""
    import pandas as pd

    video, root, output = Path(video).resolve(), Path(root), Path(output)
    root.mkdir(parents=True, exist_ok=True)
    stat = video.stat()
    fingerprint = dict(source=str(video), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                       parts=parts, frames=frames, format_version=1)
    manifest = root / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != fingerprint:
            raise ValueError('Input or settings changed. Choose a different output folder.')
    else:
        atomic_json(manifest, fingerprint)
    if output.exists():
        table = pd.read_pickle(output)
        return len(table), int(table['part'].nunique()) if len(table) else 0
    source_root = root / 'source'
    source = source_root / video.stem
    alignment = source / 'align.json'
    if alignment.exists():
        try:
            saved = json.loads(alignment.read_text(encoding='utf-8'))
            if not isinstance(saved, dict) or not isinstance(saved.get('words'), list) or not (source / f'{video.stem}.wav').exists():
                raise ValueError('Incomplete source checkpoint')
        except (ValueError, OSError):
            # Preserve an interrupted checkpoint before regenerating it.
            alignment.rename(alignment.with_name(f'align.invalid-{os.stat(alignment).st_mtime_ns}.json'))
    api.whisper_step([video], source_root)
    api.mfa_step([source], source_root)
    words = json.loads((source / 'align.json').read_text(encoding='utf-8'))['words']
    plan = plan_parts(words, video_duration(video), parts)
    atomic_json(root / 'split_plan.json', plan)
    if not plan:
        empty = pd.DataFrame(columns=['video', 'word', 'start', 'end', 'real_frames', 'frames',
                                      'word_id', 'source_path', 'part', 'part_start', 'part_end'])
        save_dataframe(output, empty)
        return 0, 0
    with ThreadPoolExecutor(max_workers=min(workers, len(plan))) as pool:
        futures = [pool.submit(process_part, api, video, root, i, part, words, frames, gpu_lock)
                   for i, part in enumerate(plan)]
        paths = [future.result() for future in futures]
    table = pd.concat([pd.read_pickle(path) for path in paths], ignore_index=True)
    if len(table):
        table = table.sort_values(['word_id'], kind='stable').reset_index(drop=True)
    save_dataframe(output, table)
    return len(table), len(plan)


def run_preprocessed(api, pipeline, parts=4, workers=4, log_every=3, combine=True):
    """Run videos independently, log progress and optionally merge all outputs."""
    if min(parts, workers, log_every) < 1:
        raise ValueError('Parts, workers and log interval must be positive')
    output = pipeline.output / 'preprocessed'
    if str(output).startswith('/content/drive'):
        from google.colab import drive
        drive.mount('/content/drive')
    output.mkdir(parents=True, exist_ok=True)
    videos = pipeline.find_videos()
    tracker = ProgressTracker(output / 'progress.csv', log_every)
    gpu_lock = threading.Lock()
    completed = []
    failures = 0
    try:
        pending = [v for v in videos if not (output / v.stem / f'data_{pipeline.frames}f.pkl').exists()]
        if pending:
            import importlib.util
            import sys
            import urllib.request
            if importlib.util.find_spec('mediapipe') is None:
                api.run(sys.executable, '-m', 'pip', 'install', '-q', 'mediapipe')
            api.setup_talknet()
            if not api.model_path.exists():
                urllib.request.urlretrieve(api.MODEL_URL, api.model_path)
        for video in videos:
            destination = output / video.stem / f'data_{pipeline.frames}f.pkl'
            try:
                words, actual_parts = preprocess_video(api, video, output / '.work' / video.stem,
                                                      destination, parts, workers, pipeline.frames, gpu_lock)
                completed.append(destination)
                tracker.record(video.name, 'complete', words, actual_parts, destination)
                print(video.name, 'complete:', words, 'words')
            except Exception as exc:
                failures += 1
                tracker.record(video.name, 'failed', error=exc)
                print(video.name, 'failed:', exc)
    finally:
        tracker.save()
    if combine:
        import pandas as pd
        if completed:
            merged = pd.concat([pd.read_pickle(path) for path in completed], ignore_index=True)
            save_dataframe(output / f'dataset_{pipeline.frames}f.pkl', merged)
            print('Combined dataset:', output / f'dataset_{pipeline.frames}f.pkl')
    print('Progress log:', output / 'progress.csv')
    print('Videos completed:', len(completed), 'failed:', failures)
    return failures
