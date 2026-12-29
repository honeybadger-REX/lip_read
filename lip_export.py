"""Export portable per-word NumPy arrays and a relative-path training CSV."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

FIELDS = ('frame_path', 'start', 'end', 'label', 'real_frames', 'video_id')


def _check_id(video_id):
    if not video_id or video_id in ('.', '..') or '/' in video_id or '\\' in video_id:
        raise ValueError('Invalid video ID for frame export')


def _signature(fingerprint):
    data = json.dumps(fingerprint, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def legacy_fingerprint(path, frames, crop_mode='mouth'):
    stat = Path(path).stat()
    fp = dict(mode='legacy', size=stat.st_size, mtime_ns=stat.st_mtime_ns, frames=frames)
    if crop_mode != 'mouth':
        fp['crop_mode'] = crop_mode
    return fp


def frame_export_exists(output, video_id, fingerprint, allow_any_signature=False):
    _check_id(video_id)
    folder = Path(output) / 'frames' / video_id
    if not folder.exists():
        return False
    manifest = folder / 'manifest.json'
    index = folder / 'index.csv'
    if not manifest.is_file() or not index.is_file():
        raise ValueError(f'Incomplete frame export: {folder}. Choose a new output folder.')
    info = json.loads(manifest.read_text(encoding='utf-8'))
    if not allow_any_signature and info['signature'] != _signature(fingerprint):
        raise ValueError('Frame export settings changed. Choose a different output folder.')
    with index.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != info['rows'] or any(
        r['frame_path'] != f'frames/{video_id}/word_{i:06d}.npy'
        or not (Path(output) / r['frame_path']).is_file() for i, r in enumerate(rows)
    ):
        raise ValueError(f'Incomplete frame export: {folder}. Choose a new output folder.')
    return True


def export_frames(table, output, video_id, fingerprint, expected_shape=None):
    """Write one .npy per word. Paths in the CSV are relative to output."""
    if frame_export_exists(output, video_id, fingerprint):
        return
    output = Path(output)
    root = output / 'frames'
    root.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.tmp-', dir=root))
    try:
        with (temp / 'index.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for i, (_, row) in enumerate(table.iterrows()):
                frames = row['frames']
                if hasattr(frames, 'detach'):
                    frames = frames.detach().cpu().numpy()
                frames = np.asarray(frames)
                if (frames.ndim != 3 or frames.shape[1] < 1 or frames.shape[2] < 1
                        or not np.issubdtype(frames.dtype, np.number)):
                    raise ValueError(f'Expected numeric [T,H,W] frames at row {i}')
                if expected_shape is not None and frames.shape[1:] != tuple(expected_shape):
                    raise ValueError(f'Expected numeric [T,{expected_shape[0]},{expected_shape[1]}] frames at row {i}')
                start, end = float(row['start']), float(row['end'])
                length = int(row['real_frames'])
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end
                        and 0 < length <= len(frames)):
                    raise ValueError(f'Invalid timestamps or frame count at row {i}')
                name = f'word_{i:06d}.npy'
                np.save(temp / name, frames, allow_pickle=False)
                writer.writerow(dict(frame_path=f'frames/{video_id}/{name}', start=start, end=end,
                                     label=str(row['word']), real_frames=length, video_id=video_id))
        (temp / 'manifest.json').write_text(json.dumps(dict(signature=_signature(fingerprint),
                                                            rows=len(table))), encoding='utf-8')
        os.replace(temp, root / video_id)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def write_dataset_csv(output):
    """Atomically rebuild the shared CSV from completed per-video indices."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='dataset-', suffix='.tmp', dir=output)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for index in sorted((output / 'frames').glob('*/index.csv')):
                if index.parent.name.startswith('.tmp-') or not (index.parent / 'manifest.json').is_file():
                    continue
                with index.open(newline='', encoding='utf-8') as src:
                    reader = csv.DictReader(src)
                    if tuple(reader.fieldnames or ()) != FIELDS:
                        raise ValueError(f'Unexpected CSV columns in {index}')
                    writer.writerows(reader)
        os.replace(name, output / 'dataset.csv')
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return output / 'dataset.csv'


def export_existing(output, frames=29):
    """Backfill existing preprocessing ZIPs or whole-video pickle folders."""
    import pandas as pd
    from lip_preprocess import read_archive_summary, read_archived_table

    output = Path(output)
    if not output.is_dir():
        raise FileNotFoundError(output)
    count = 0
    for archive in sorted(output.glob('*.zip')):
        if archive.name.startswith('_combined_'):
            continue
        import zipfile
        with zipfile.ZipFile(archive) as z:
            fingerprint = json.loads(z.read('summary.json'))['fingerprint']
        read_archive_summary(archive, fingerprint)
        if fingerprint['frames'] != frames:
            continue
        video_id = archive.stem
        if not frame_export_exists(output, video_id, fingerprint):
            export_frames(read_archived_table(archive), output, video_id, fingerprint)
        count += 1
        write_dataset_csv(output)
    for path in sorted(output.glob(f'*/data_{frames}f.pkl')):
        video_id = path.parent.name
        if video_id in ('frames', '.work'):
            continue
        fingerprint = legacy_fingerprint(path, frames)
        if not frame_export_exists(output, video_id, fingerprint):
            export_frames(pd.read_pickle(path), output, video_id, fingerprint)
        count += 1
        write_dataset_csv(output)
    if not count:
        raise FileNotFoundError(f'No {frames}-frame video outputs found in {output}')
    print('Saved:', write_dataset_csv(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export existing lip_read results to frames and CSV.')
    parser.add_argument('output', help='Folder containing video ZIPs or video result folders')
    parser.add_argument('--frames', type=int, default=29)
    args = parser.parse_args()
    export_existing(args.output, args.frames)
