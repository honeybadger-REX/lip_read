"""Extract temporary per-video audio and keep its source metadata separately."""

import json
import os
import subprocess
import tempfile
import wave
from pathlib import Path


def has_audio_files(folder):
    """Return whether the folder contains any WAV files."""
    folder = Path(folder)
    return folder.is_dir() and any(p.is_file() for p in folder.glob('*.wav'))


def needs_alignment_audio(alignment):
    """Return whether transcription or alignment still needs the WAV."""
    alignment = Path(alignment)
    if not alignment.exists():
        return True
    words = json.loads(alignment.read_text(encoding='utf-8'))['words']
    return bool(words) and not any('mfa_start' in word for word in words)


def _save_metadata(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _valid_wav(path):
    try:
        with wave.open(str(path), 'rb') as audio:
            return (audio.getnchannels() == 1 and audio.getsampwidth() == 2
                    and audio.getframerate() == 16000 and audio.getnframes() > 0)
    except (OSError, EOFError, wave.Error):
        return False


def prepare_audio(video, audio_folder, metadata_folder, video_id):
    """Extract one WAV or reuse a matching checkpoint. Never modify the video."""
    video = Path(video).resolve()
    if not video_id or Path(video_id).name != video_id or video_id in ('.', '..') or '\\' in video_id:
        raise ValueError('Invalid video ID')
    audio_folder, metadata_folder = Path(audio_folder), Path(metadata_folder)
    audio_folder.mkdir(parents=True, exist_ok=True)
    metadata_folder.mkdir(parents=True, exist_ok=True)
    audio_path = (audio_folder / f'{video_id}.wav').resolve()
    metadata_path = metadata_folder / f'{video_id}.json'
    stat = video.stat()
    source = dict(video_path=str(video), video_size=stat.st_size, video_mtime_ns=stat.st_mtime_ns)
    previous = None
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding='utf-8'))
        if any(previous.get(k) != v for k, v in source.items()) or previous.get('audio_path') != str(audio_path):
            raise ValueError('Audio metadata belongs to a different input. Choose a different output folder.')
    if has_audio_files(audio_folder) and audio_path.exists():
        if previous is None or previous.get('status') != 'ready':
            raise ValueError(f'Untracked audio file already exists: {audio_path}')
        if _valid_wav(audio_path):
            return audio_path
        raise ValueError(f'Existing audio checkpoint is invalid: {audio_path}')
    fd, name = tempfile.mkstemp(dir=audio_folder, suffix='.wav')
    os.close(fd)
    try:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-vn', '-ac', '1',
                        '-ar', '16000', '-c:a', 'pcm_s16le', name], check=True)
        if not _valid_wav(name):
            raise ValueError(f'No usable audio extracted from {video}')
        os.replace(name, audio_path)
        _save_metadata(metadata_path, dict(source, audio_path=str(audio_path), status='ready'))
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return audio_path


def remove_processed_audio(audio_path, metadata_folder, video_id):
    """Remove only the tracked generated WAV after alignment succeeds."""
    audio_path = Path(audio_path).resolve()
    metadata_path = Path(metadata_folder) / f'{video_id}.json'
    data = json.loads(metadata_path.read_text(encoding='utf-8'))
    if data.get('audio_path') != str(audio_path) or audio_path.name != f'{video_id}.wav':
        raise ValueError('Audio metadata does not match the generated file')
    if audio_path.exists():
        audio_path.unlink()
    data['status'] = 'removed_after_alignment'
    _save_metadata(metadata_path, data)
