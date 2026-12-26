import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from lip_audio import has_audio_files, prepare_audio, remove_processed_audio


class AudioTests(unittest.TestCase):
    def test_extract_reuse_and_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'video.mp4'
            video.write_bytes(b'video')
            audio, metadata = root / 'audio', root / 'metadata'
            self.assertFalse(has_audio_files(audio))

            def extract(args, check):
                with wave.open(args[-1], 'wb') as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(16000)
                    out.writeframes(b'\0' * 320)

            with patch('lip_audio.subprocess.run', side_effect=extract) as ffmpeg:
                path = prepare_audio(video, audio, metadata, 'video')
                self.assertTrue(has_audio_files(audio))
                self.assertEqual(prepare_audio(video, audio, metadata, 'video'), path)
                ffmpeg.assert_called_once()
            info = json.loads((metadata / 'video.json').read_text())
            self.assertEqual(info['video_path'], str(video.resolve()))
            remove_processed_audio(path, metadata, 'video')
            self.assertFalse(path.exists())
            self.assertTrue(video.exists())
            self.assertEqual(json.loads((metadata / 'video.json').read_text())['status'],
                             'removed_after_alignment')

    def test_does_not_overwrite_untracked_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'video.mp4'
            video.write_bytes(b'video')
            audio = root / 'audio'
            audio.mkdir()
            (audio / 'video.wav').write_bytes(b'existing')
            with self.assertRaises(ValueError):
                prepare_audio(video, audio, root / 'metadata', 'video')
            self.assertEqual((audio / 'video.wav').read_bytes(), b'existing')
