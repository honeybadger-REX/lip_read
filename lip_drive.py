"""Atomic per-video sync to Google Drive after all processing completes.

Only fully processed and verified videos are added to the Drive destination.
Metadata files (index.csv, manifest.json, .completed/<id>.json, dataset.csv)
are written only after all frame files for the video finish copying.
"""

import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

from lip_export import FIELDS, _check_id, _signature, frame_export_exists, write_dataset_csv


def _copy_verified_file(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=dst.name + '.', suffix='.tmp', dir=dst.parent)
    os.close(fd)
    try:
        shutil.copy2(src, name)
        if os.path.getsize(name) != src.stat().st_size:
            raise IOError(f'Size mismatch copying {src.name} to Drive')
        os.replace(name, dst)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        Path(name).write_text(json.dumps(value, indent=2), encoding='utf-8')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def is_video_done_in_drive(drive_output, video_id, fingerprint, output_style='small',
                           allow_any_signature=False):
    """Return True when Drive already holds a complete export for video_id."""
    _check_id(video_id)
    drive_output = Path(drive_output)
    if not frame_export_exists(drive_output, video_id, fingerprint,
                               allow_any_signature=allow_any_signature):
        return False
    if output_style == 'large':
        return (drive_output / f'{video_id}.zip').is_file()
    done = drive_output / '.completed' / f'{video_id}.json'
    if not done.is_file():
        return allow_any_signature
    info = json.loads(done.read_text(encoding='utf-8'))
    if not allow_any_signature and info.get('fingerprint') != fingerprint:
        raise ValueError(f'Drive completion metadata mismatch for {video_id}. Choose a new folder.')
    return True


def sync_video_to_drive(local_output, drive_output, video_id, archive_path=None, completion_meta=None):
    """Copy one completed video's frames and metadata atomically to Google Drive.

    Frames (.npy) are copied and size-verified into a sibling temp directory first;
    index.csv and manifest.json are written into that temp directory last, and the
    folder is atomically renamed into drive_output/frames/<video_id>/.
    """
    _check_id(video_id)
    local_output, drive_output = Path(local_output), Path(drive_output)
    src_dir = local_output / 'frames' / video_id
    src_index = src_dir / 'index.csv'
    src_manifest = src_dir / 'manifest.json'
    if not src_manifest.is_file() or not src_index.is_file():
        raise ValueError(f'Cannot sync incomplete video export to Drive: {src_dir}')

    manifest = json.loads(src_manifest.read_text(encoding='utf-8'))
    with src_index.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != manifest['rows']:
        raise ValueError(f'Incomplete index.csv for {video_id}: expected {manifest["rows"]} rows')

    # Verify source frames exist locally before touching Drive.
    frame_names = []
    for i, row in enumerate(rows):
        expected = f'frames/{video_id}/word_{i:06d}.npy'
        name = f'word_{i:06d}.npy'
        if row['frame_path'] != expected or not (src_dir / name).is_file():
            raise ValueError(f'Missing source frame file: {src_dir / name}')
        frame_names.append(name)

    drive_frames_root = drive_output / 'frames'
    drive_frames_root.mkdir(parents=True, exist_ok=True)
    dst_dir = drive_frames_root / video_id

    need_frame_copy = True
    if dst_dir.exists():
        dst_manifest_path = dst_dir / 'manifest.json'
        dst_index_path = dst_dir / 'index.csv'
        if not dst_manifest_path.is_file() or not dst_index_path.is_file():
            raise ValueError(f'Incomplete Drive frame export: {dst_dir}. Choose a new folder.')
        dst_manifest = json.loads(dst_manifest_path.read_text(encoding='utf-8'))
        if dst_manifest.get('signature') != manifest.get('signature'):
            raise ValueError(f'Drive export settings changed for {video_id}. Choose a new folder.')
        if all((dst_dir / name).is_file() and (dst_dir / name).stat().st_size == (src_dir / name).stat().st_size
               for name in frame_names):
            need_frame_copy = False
        else:
            raise ValueError(f'Drive export is corrupted for {video_id}. Choose a new folder.')

    if need_frame_copy:
        temp = Path(tempfile.mkdtemp(prefix=f'.tmp-{video_id}-', dir=drive_frames_root))
        try:
            # 1. Copy and verify all frame arrays first (no metadata in Drive yet).
            for name in frame_names:
                s = src_dir / name
                d = temp / name
                shutil.copy2(s, d)
                if d.stat().st_size != s.stat().st_size:
                    raise IOError(f'Size mismatch copying {s.name} to Drive')
            # 2. Only after every frame is verified, add per-video info files.
            shutil.copy2(src_index, temp / 'index.csv')
            shutil.copy2(src_manifest, temp / 'manifest.json')
            os.replace(temp, dst_dir)
        finally:
            if temp.exists():
                shutil.rmtree(temp)

    if archive_path is not None:
        archive_path = Path(archive_path)
        if not archive_path.is_file():
            raise FileNotFoundError(f'Archive missing for Drive sync: {archive_path}')
        dst_archive = drive_output / archive_path.name
        if not (dst_archive.is_file() and dst_archive.stat().st_size == archive_path.stat().st_size):
            _copy_verified_file(archive_path, dst_archive)

    if completion_meta is not None:
        _write_json_atomic(drive_output / '.completed' / f'{video_id}.json', completion_meta)

    return dst_dir


def update_drive_dataset_csv(drive_output):
    """Rebuild dataset.csv on Drive from completed video folders only."""
    drive_output = Path(drive_output)
    if (drive_output / 'frames').is_dir():
        return write_dataset_csv(drive_output)
    return None


class DriveCsvWriter:
    """Incrementally update Drive dataset.csv without rescanning every Drive folder.

    Avoids O(N^2) Google Drive FUSE directory reads: loads existing completed rows
    once, then reads only the newly completed video's local index.csv and atomically
    rewrites dataset.csv on Drive.
    """
    def __init__(self, drive_output):
        self.drive_output = Path(drive_output)
        self.csv_path = self.drive_output / 'dataset.csv'
        self._loaded = False
        self._rows_by_video = {}

    def _load_once(self):
        if self._loaded:
            return
        self._loaded = True
        if self.csv_path.is_file():
            with self.csv_path.open(newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                if tuple(reader.fieldnames or ()) == FIELDS:
                    for row in reader:
                        self._rows_by_video.setdefault(row['video_id'], []).append(row)
                    return
        frames_root = self.drive_output / 'frames'
        if frames_root.is_dir():
            for index in sorted(frames_root.glob('*/index.csv')):
                if index.parent.name.startswith('.tmp-') or not (index.parent / 'manifest.json').is_file():
                    continue
                with index.open(newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    if tuple(reader.fieldnames or ()) != FIELDS:
                        raise ValueError(f'Unexpected CSV columns in {index}')
                    self._rows_by_video[index.parent.name] = list(reader)

    def append_video(self, local_output, video_id):
        """Read one completed video's local index.csv and atomically update Drive dataset.csv."""
        self._load_once()
        local_index = Path(local_output) / 'frames' / video_id / 'index.csv'
        with local_index.open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f'Unexpected CSV columns in {local_index}')
            self._rows_by_video[video_id] = list(reader)
        self.drive_output.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='dataset-', suffix='.tmp', dir=self.drive_output)
        try:
            with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                for key in sorted(self._rows_by_video):
                    writer.writerows(self._rows_by_video[key])
            os.replace(name, self.csv_path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        return self.csv_path
