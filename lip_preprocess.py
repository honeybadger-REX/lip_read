"""Optional timestamp-based video splitting, processing and dataset assembly."""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from lip_audio import prepare_audio, remove_processed_audio
from lip_export import export_frames, frame_export_exists, write_dataset_csv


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


def source_fingerprint(video, parts, frames, transcribe_chunk_seconds=0, transcribe_overlap=2):
    video = Path(video).resolve()
    stat = video.stat()
    fingerprint = dict(source=str(video), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                       parts=parts, frames=frames, format_version=1)
    if transcribe_chunk_seconds:
        fingerprint['transcription'] = dict(chunk_seconds=transcribe_chunk_seconds,
                                            overlap=transcribe_overlap)
    return fingerprint


def video_keys(videos, input_root):
    """Keep old names for unique stems and disambiguate collisions by path."""
    counts = {}
    for video in videos:
        key = video.stem.casefold()
        counts[key] = counts.get(key, 0) + 1
    reserved = {v.stem.casefold() for v in videos if counts[v.stem.casefold()] == 1}
    keys = {}
    for video in videos:
        if counts[video.stem.casefold()] == 1:
            keys[video] = video.stem
            continue
        relative = video.relative_to(input_root).as_posix()
        digest = hashlib.sha256(relative.encode('utf-8')).hexdigest()
        for length in range(10, 65, 2):
            candidate = f'{video.stem[:100]}__{digest[:length]}'
            if candidate.casefold() not in reserved:
                break
        else:
            raise ValueError('Could not assign unique video IDs')
        reserved.add(candidate.casefold())
        keys[video] = candidate
    return keys


def work_snapshot(root):
    """List staged files, refusing links before archiving or deleting anything."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Invalid staging directory')
    files = {}
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError(f'Cannot archive staging links: {path}')
        if path.is_file():
            stat = path.stat()
            files[path.relative_to(root).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return files


def write_zip(destination, entries, metadata=None):
    """Write and verify a ZIP before replacing the destination."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=destination.name + '.', suffix='.tmp', dir=destination.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(name, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for arcname, path in entries:
                archive.write(path, arcname)
            if metadata is not None:
                archive.writestr('summary.json', json.dumps(metadata, indent=2))
        with zipfile.ZipFile(name) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f'ZIP verification failed: {bad}')
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def archive_video(root, data_path, destination, fingerprint, words, parts, keep_work=False):
    root, data_path, destination = Path(root), Path(data_path), Path(destination)
    snapshot = work_snapshot(root)
    data_name = f"data_{fingerprint['frames']}f.pkl"
    entries = [(data_name, data_path)]
    for relative in sorted(snapshot):
        path = root / relative
        if path.resolve() != data_path.resolve():
            entries.append(('work/' + relative, path))
    summary = dict(fingerprint=fingerprint, words=words, parts=parts, data_file=data_name)
    write_zip(destination, entries, summary)
    # Only remove our staging directory if it is unchanged since it was archived.
    if not keep_work and root.resolve().parent == (destination.parent / '.work').resolve():
        if work_snapshot(root) == snapshot:
            try:
                shutil.rmtree(root)
                try:
                    root.parent.rmdir()
                except OSError:
                    pass  # Other videos may still have resumable work.
            except OSError as exc:
                print('ZIP is saved; could not remove all staging files:', exc)
        else:
            print('Staging changed during archiving; keeping:', root)
    return summary


def read_archive_summary(path, fingerprint):
    with zipfile.ZipFile(path) as archive:
        summary = json.loads(archive.read('summary.json'))
        if summary['fingerprint'] != fingerprint:
            raise ValueError('Input or settings changed. Choose a different output folder.')
        archive.getinfo(summary['data_file'])
        return summary


def read_archived_table(path):
    import pandas as pd
    with zipfile.ZipFile(path) as archive:
        summary = json.loads(archive.read('summary.json'))
        return pd.read_pickle(archive.open(summary['data_file']))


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
        table['video_id'] = root.name
        table['source_path'] = str(video)
        table['part'] = part_index
        table['part_start'] = start
        table['part_end'] = end
        save_dataframe(result_path, table)
    return result_path


def preprocess_video(api, video, root, output, parts, workers, frames, gpu_lock,
                     transcribe_chunk_seconds=0, transcribe_overlap=2):
    """Align the source, split at safe timestamps, process and merge parts."""
    import pandas as pd

    video, root, output = Path(video).resolve(), Path(root), Path(output)
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = source_fingerprint(video, parts, frames, transcribe_chunk_seconds, transcribe_overlap)
    manifest = root / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != fingerprint:
            raise ValueError('Input or settings changed. Choose a different output folder.')
    else:
        if any(root.iterdir()):
            raise ValueError('Unrecognized staging directory. Choose a different output folder.')
        atomic_json(manifest, fingerprint)
    if output.exists():
        table = pd.read_pickle(output)
        return len(table), int(table['part'].nunique()) if len(table) else 0
    source_root = root / 'source'
    source = source_root / video.stem
    alignment = source / 'align.json'
    saved = None
    if alignment.exists():
        try:
            saved = json.loads(alignment.read_text(encoding='utf-8'))
            if not isinstance(saved, dict) or not isinstance(saved.get('words'), list):
                raise ValueError('Incomplete source checkpoint')
        except (ValueError, OSError):
            # Preserve an interrupted checkpoint before regenerating it.
            alignment.rename(alignment.with_name(f'align.invalid-{os.stat(alignment).st_mtime_ns}.json'))
            saved = None
    needs_audio = saved is None or (bool(saved['words']) and
                                    not any('mfa_start' in w for w in saved['words']))
    if needs_audio:
        output_root = root.parent.parent
        metadata_folder = output_root / 'audio_metadata'
        audio = prepare_audio(video, output_root / 'audio', metadata_folder, root.name)
        if transcribe_chunk_seconds:
            from lip_chunks import transcribe_windows
            transcribe_windows(api, video, source_root, root / 'transcription_chunks',
                               transcribe_chunk_seconds, transcribe_overlap, audio_path=audio)
        else:
            api.whisper_step([video], source_root, audio_paths={video: audio})
        api.mfa_step([source], source_root, audio_paths={video.stem: audio})
        remove_processed_audio(audio, metadata_folder, root.name)
    words = json.loads((source / 'align.json').read_text(encoding='utf-8'))['words']
    plan = plan_parts(words, video_duration(video), parts)
    atomic_json(root / 'split_plan.json', plan)
    if not plan:
        empty = pd.DataFrame(columns=['video', 'word', 'start', 'end', 'real_frames', 'frames',
                                      'word_id', 'video_id', 'source_path', 'part', 'part_start', 'part_end'])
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


def run_preprocessed(api, pipeline, parts=4, workers=4, log_every=3, combine=True, keep_work=False,
                     transcribe_chunk_seconds=0, transcribe_overlap=2):
    """Run videos independently, log progress and optionally merge all outputs."""
    if min(parts, workers, log_every) < 1:
        raise ValueError('Parts, workers and log interval must be positive')
    output = pipeline.output / 'preprocessed'
    api.ensure_drive_mounted(pipeline.input, pipeline.output)
    output.mkdir(parents=True, exist_ok=True)
    videos = pipeline.find_videos(allow_duplicate_stems=True)
    if any(v.stem in ('', '.', '..') for v in videos):
        raise ValueError('Video names must have a valid file stem')
    keys = video_keys(videos, pipeline.input)
    combined_name = f'_combined_dataset_{pipeline.frames}f.zip'
    if combine and any(keys[v] + '.zip' == combined_name for v in videos):
        raise ValueError(f'Video name conflicts with reserved archive {combined_name}')
    tracker = ProgressTracker(output / 'progress.csv', log_every)
    gpu_lock = threading.Lock()
    completed = []
    failures = 0
    try:
        pending = [v for v in videos if not (output / f'{keys[v]}.zip').exists()]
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
            video_id = keys[video]
            destination = output / f'{video_id}.zip'
            root = output / '.work' / video_id
            try:
                fingerprint = source_fingerprint(video, parts, pipeline.frames,
                                                 transcribe_chunk_seconds, transcribe_overlap)
                if destination.exists():
                    summary = read_archive_summary(destination, fingerprint)
                else:
                    legacy = output / video_id / f'data_{pipeline.frames}f.pkl'
                    data_path = legacy if legacy.exists() and (root / 'manifest.json').exists() else root / f'data_{pipeline.frames}f.pkl'
                    words, actual_parts = preprocess_video(api, video, root, data_path, parts, workers,
                                                           pipeline.frames, gpu_lock,
                                                           transcribe_chunk_seconds, transcribe_overlap)
                    summary = archive_video(root, data_path, destination, fingerprint, words,
                                            actual_parts, keep_work=keep_work)
                if not frame_export_exists(output, video_id, fingerprint):
                    export_frames(read_archived_table(destination), output, video_id, fingerprint)
                words, actual_parts = summary['words'], summary['parts']
                completed.append(destination)
                tracker.record(video_id, 'complete', words, actual_parts, destination)
                if len(completed) % log_every == 0:
                    write_dataset_csv(output)
                print(video.name, 'complete:', words, 'words')
            except Exception as exc:
                failures += 1
                tracker.record(video_id, 'failed', error=exc)
                print(video.name, 'failed:', exc)
            finally:
                api.kill()
    finally:
        tracker.save()
        if (output / 'frames').is_dir():
            write_dataset_csv(output)
    if combine:
        import pandas as pd
        if completed:
            merged = pd.concat([read_archived_table(path) for path in completed], ignore_index=True)
            with tempfile.TemporaryDirectory() as tmp:
                data_path = Path(tmp) / f'dataset_{pipeline.frames}f.pkl'
                save_dataframe(data_path, merged)
                write_zip(output / combined_name, [(data_path.name, data_path)])
            print('Combined dataset:', output / combined_name)
    print('Progress log:', output / 'progress.csv')
    print('Videos completed:', len(completed), 'failed:', failures)
    return failures
