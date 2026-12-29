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


def source_fingerprint(video, parts, frames, transcribe_chunk_seconds=0, transcribe_overlap=2,
                       asr_config=None, video_frames_once=False, crop_mode='mouth'):
    video = Path(video).resolve()
    stat = video.stat()
    fingerprint = dict(source=str(video), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                       parts=parts, frames=frames, format_version=2)
    if transcribe_chunk_seconds:
        fingerprint['transcription'] = dict(chunk_seconds=transcribe_chunk_seconds,
                                            overlap=transcribe_overlap)
    if asr_config:
        fingerprint['asr_backend'] = asr_config
    if video_frames_once:
        fingerprint['video_frames_once'] = True
    if crop_mode != 'mouth':
        fingerprint['crop_mode'] = crop_mode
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


def process_part(api, video, root, part_index, part, words, frames, gpu_lock,
                 talknet_worker=None, whole_source=False, crop_mode='mouth'):
    """Process one part with its own pipeline object and persistent results."""
    import pandas as pd

    start, end, first, last = part
    state = root / 'parts' / f'part_{part_index:03d}'
    result_path = state / 'result.pkl'
    if result_path.exists():
        return result_path
    state.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        clip = video if whole_source else Path(tmp) / f'part_{part_index:03d}.mp4'
        if not whole_source:
            cut_video(video, clip, start, end)
        pipeline = api.LipPipeline(clip.parent, state, frames_per_word=frames, batch_size=1,
                                   crop_mode=crop_mode)
        folder = state / f'part_{part_index:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / 'align.json', {'video': video.name,
                    'words': relative_words(words, start, first, last)})
        # Serialize GPU-heavy TalkNet runs. Other part work can run concurrently.
        with gpu_lock:
            if talknet_worker is None:
                api.talknet_step(folder, clip, target_frames=frames, crop_mode=crop_mode)
            else:
                api.talknet_step(folder, clip, worker=talknet_worker, target_frames=frames,
                                 crop_mode=crop_mode)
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


def prepare_video_state(video, root, parts, frames, transcribe_chunk_seconds=0, transcribe_overlap=2,
                        asr_config=None, video_frames_once=False, crop_mode='mouth'):
    video, root = Path(video).resolve(), Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = source_fingerprint(video, parts, frames, transcribe_chunk_seconds, transcribe_overlap,
                                     asr_config, video_frames_once, crop_mode)
    manifest = root / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != fingerprint:
            raise ValueError('Input or settings changed. Choose a different output folder.')
    else:
        if any(root.iterdir()):
            raise ValueError('Unrecognized staging directory. Choose a different output folder.')
        atomic_json(manifest, fingerprint)
    return fingerprint


def alignment_source(root, video):
    return Path(root) / 'source' / Path(video).stem


def alignment_needs_audio(root, video):
    alignment = alignment_source(root, video) / 'align.json'
    if not alignment.exists():
        return True
    try:
        saved = json.loads(alignment.read_text(encoding='utf-8'))
        if not isinstance(saved, dict) or not isinstance(saved.get('words'), list):
            raise ValueError('Incomplete source checkpoint')
    except (ValueError, OSError):
        alignment.rename(alignment.with_name(f'align.invalid-{os.stat(alignment).st_mtime_ns}.json'))
        return True
    if (Path(root) / 'alignment_complete.json').exists():
        return False
    return bool(saved['words']) and not any('mfa_start' in w for w in saved['words'])


def transcribe_video(api, video, root, audio, seconds, overlap, session=None):
    source_root = Path(root) / 'source'
    if seconds:
        from lip_chunks import transcribe_windows
        transcribe_windows(api, video, source_root, Path(root) / 'transcription_chunks',
                           seconds, overlap, audio_path=audio, session=session)
    else:
        api.whisper_step([video], source_root, audio_paths={video: audio}, session=session)


def preprocess_video(api, video, root, output, parts, workers, frames, gpu_lock,
                     transcribe_chunk_seconds=0, transcribe_overlap=2, session=None, talknet_worker=None,
                     asr_config=None, video_frames_once=False, crop_mode='mouth'):
    """Align the source, split at safe timestamps, process and merge parts."""
    import pandas as pd

    video, root, output = Path(video).resolve(), Path(root), Path(output)
    prepare_video_state(video, root, parts, frames, transcribe_chunk_seconds, transcribe_overlap,
                        asr_config, video_frames_once, crop_mode)
    if output.exists():
        table = pd.read_pickle(output)
        return len(table), int(table['part'].nunique()) if len(table) else 0
    source_root = root / 'source'
    source = alignment_source(root, video)
    if alignment_needs_audio(root, video):
        output_root = root.parent.parent
        metadata_folder = output_root / 'audio_metadata'
        audio = prepare_audio(video, output_root / 'audio', metadata_folder, root.name)
        transcribe_video(api, video, root, audio, transcribe_chunk_seconds, transcribe_overlap, session)
        api.mfa_step([source], source_root, audio_paths={video.stem: audio})
        atomic_json(root / 'alignment_complete.json', {'complete': True})
        remove_processed_audio(audio, metadata_folder, root.name)
    words = json.loads((source / 'align.json').read_text(encoding='utf-8'))['words']
    plan = plan_parts(words, video_duration(video), parts)
    atomic_json(root / 'split_plan.json', plan)
    if not plan:
        empty = pd.DataFrame(columns=['video', 'word', 'start', 'end', 'real_frames', 'frames',
                                      'word_id', 'video_id', 'source_path', 'part', 'part_start', 'part_end'])
        save_dataframe(output, empty)
        return 0, 0
    if video_frames_once:
        whole = (0.0, plan[-1][1], 0, len(words))
        path = process_part(api, video, root, 0, whole, words, frames, gpu_lock, talknet_worker, True,
                            crop_mode=crop_mode)
        table = pd.read_pickle(path)
        if len(table):
            by_word = {word_id: (i, start, end) for i, (start, end, first, last) in enumerate(plan)
                       for word_id in range(first, last)}
            table['part'] = [by_word[w][0] for w in table['word_id']]
            table['part_start'] = [by_word[w][1] for w in table['word_id']]
            table['part_end'] = [by_word[w][2] for w in table['word_id']]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(plan))) as pool:
            futures = [pool.submit(process_part, api, video, root, i, part, words, frames, gpu_lock,
                                   talknet_worker, False, crop_mode)
                       for i, part in enumerate(plan)]
            paths = [future.result() for future in futures]
        table = pd.concat([pd.read_pickle(path) for path in paths], ignore_index=True)
    if len(table):
        table = table.sort_values(['word_id'], kind='stable').reset_index(drop=True)
    save_dataframe(output, table)
    return len(table), len(plan)



def run_preprocessed(api, pipeline, **options):
    from lip_run import run_pipeline
    return run_pipeline(api, pipeline, **options)
