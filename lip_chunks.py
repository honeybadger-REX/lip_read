"""Fixed-time, overlapping transcription windows for the optional pipeline."""

import importlib.util
import json
import os
import re
import sys
import tempfile
import wave
from pathlib import Path

from lip_preprocess import atomic_json


def make_windows(duration, seconds, overlap):
    if duration <= 0 or seconds <= 0 or overlap < 0 or 2 * overlap >= seconds:
        raise ValueError('Invalid transcription window length or overlap')
    windows = []
    start = 0.0
    while start < duration:
        end = min(duration, start + seconds)
        windows.append(dict(start=max(0.0, start - overlap), end=min(duration, end + overlap),
                            core_start=start, core_end=end))
        start = end
    return windows


def merge_words(chunks):
    """Map words to the original timeline and remove overlap duplicates."""
    candidates = []
    for index, (window, words) in enumerate(chunks):
        for word in words:
            start = float(word['start']) + window['start']
            end = float(word['end']) + window['start']
            midpoint = (start + end) / 2
            if window['core_start'] <= midpoint < window['core_end']:
                candidates.append((start, end, index, dict(word, start=round(start, 3), end=round(end, 3))))
    candidates.sort(key=lambda item: (item[0], item[1]))
    result = []
    normalize = lambda text: re.sub(r"[^\w']", '', text.casefold())
    for start, end, index, word in candidates:
        duplicate = None
        for j in range(len(result) - 1, -1, -1):
            old_start, old_end, old_index, old_word = result[j]
            if old_end <= start:
                break
            shared = min(end, old_end) - max(start, old_start)
            if (index != old_index and normalize(word['word']) == normalize(old_word['word'])
                    and shared >= 0.5 * min(end - start, old_end - old_start)):
                duplicate = j
                break
        if duplicate is None:
            result.append((start, end, index, word))
        elif word.get('conf', 0) > result[duplicate][3].get('conf', 0):
            result[duplicate] = (start, end, index, word)
    return [item[3] for item in sorted(result, key=lambda item: item[0])]


def transcribe_windows(api, video, source_root, chunk_root, seconds, overlap, audio_path=None):
    """Reuse one Whisper model across windows; checkpoint each window on disk."""
    source = Path(source_root) / video.stem
    source.mkdir(parents=True, exist_ok=True)
    alignment = source / 'align.json'
    wav = Path(audio_path) if audio_path is not None else source / f'{video.stem}.wav'
    if alignment.exists() and wav.exists():
        return
    if not wav.exists():
        temporary = wav.with_name(wav.name + '.tmp')
        api.run('ffmpeg', '-y', '-loglevel', 'error', '-i', video, '-vn', '-ac', '1',
                '-ar', '16000', '-f', 'wav', temporary)
        os.replace(temporary, wav)
    with wave.open(str(wav), 'rb') as audio:
        rate = audio.getframerate()
        windows = make_windows(audio.getnframes() / rate, seconds, overlap)
    chunk_root = Path(chunk_root)
    chunk_root.mkdir(parents=True, exist_ok=True)
    paths = [chunk_root / f'chunk_{i:05d}.json' for i in range(len(windows))]
    missing = []
    for i, (path, window) in enumerate(zip(paths, windows)):
        try:
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['window'] != window or not isinstance(saved['words'], list):
                raise ValueError('Invalid chunk checkpoint')
        except (OSError, ValueError, KeyError, TypeError):
            missing.append(i)
    if missing:
        if importlib.util.find_spec('whisper') is None:
            api.run(sys.executable, '-m', 'pip', 'install', '-q', 'openai-whisper')
        import whisper
        model = whisper.load_model('large-v3', device='cuda')
        try:
            with wave.open(str(wav), 'rb') as audio, tempfile.TemporaryDirectory() as tmp:
                for i in missing:
                    window = windows[i]
                    first, last = round(window['start'] * rate), round(window['end'] * rate)
                    audio.setpos(first)
                    chunk = Path(tmp) / 'chunk.wav'
                    with wave.open(str(chunk), 'wb') as out:
                        out.setnchannels(audio.getnchannels())
                        out.setsampwidth(audio.getsampwidth())
                        out.setframerate(rate)
                        out.writeframes(audio.readframes(last - first))
                    result = model.transcribe(str(chunk), language='en', word_timestamps=True,
                                              condition_on_previous_text=False)
                    words = [dict(word=w['word'].strip(), start=float(w['start']), end=float(w['end']),
                                  conf=float(w.get('probability', 0)))
                             for segment in result['segments'] for w in segment.get('words', [])]
                    atomic_json(paths[i], dict(window=window, words=words))
                    print('Whisper window:', i + 1, '/', len(windows))
        finally:
            del model
            api.kill()
    chunks = []
    for path in paths:
        data = json.loads(path.read_text(encoding='utf-8'))
        chunks.append((data['window'], data['words']))
    atomic_json(alignment, dict(video=video.name, words=merge_words(chunks)))
