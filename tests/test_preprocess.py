import csv
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import numpy as np

import lip_preprocess as prep


def sample_words():
    return [dict(word=f'w{i}', start=i + 0.1, end=i + 0.6,
                 mfa_start=i + 0.08, mfa_end=i + 0.65) for i in range(8)]


class SplitTests(unittest.TestCase):
    def test_protects_both_alignments(self):
        words = sample_words()
        plan = prep.plan_parts(words, 8, 4)
        self.assertEqual(len(plan), 4)
        self.assertEqual(plan[0][0], 0)
        self.assertEqual(plan[-1][1], 8)
        self.assertEqual([i for _, _, a, b in plan for i in range(a, b)], list(range(8)))
        for start, end, first, last in plan:
            for w in words[first:last]:
                self.assertLessEqual(start, min(w['start'], w['mfa_start']))
                self.assertGreaterEqual(end, max(w['end'], w['mfa_end']))
        shifted = prep.relative_words(words, plan[1][0], plan[1][2], plan[1][3])
        self.assertEqual(shifted[0]['word_id'], plan[1][2])

    def test_overlapping_words_stay_together(self):
        words = [dict(word='a', start=0, end=1, mfa_end=1.5),
                 dict(word='b', start=1.2, end=2)]
        self.assertEqual(len(prep.plan_parts(words, 2, 4)), 1)
        self.assertEqual(prep.plan_parts([], 2, 4), [])

    def test_invalid_timestamps(self):
        with self.assertRaises(ValueError):
            prep.plan_parts([dict(start=0, end=float('nan'))], 2, 4)
        with self.assertRaises(ValueError):
            prep.plan_parts(sample_words(), 8, 0)

    def test_log_interval_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'progress.csv'
            log = prep.ProgressTracker(path, 3)
            log.record('a', 'complete', 2)
            log.record('b', 'failed', error='example')
            self.assertFalse(path.exists())
            log.record('c', 'complete', 3)
            with path.open(newline='', encoding='utf-8') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)
            restored = prep.ProgressTracker(path, 3)
            restored.record('b', 'complete', 4)
            restored.save()
            self.assertEqual(prep.ProgressTracker(path).rows['b']['status'], 'complete')

    def test_parallel_assembly_and_resume_with_mock_models(self):
        class FakePipeline:
            def __init__(self, *args, **kwargs):
                pass

            def crop_step(self, folder):
                (folder / 'mouth.json').write_text((folder / 'align.json').read_text())

            def build_table(self, folder):
                words = json.loads((folder / 'mouth.json').read_text())['words']
                rows = [dict(video='part', word=w['word'], start=w['start'], end=w['end'],
                             real_frames=1, frames=[1]) for w in words]
                pd.DataFrame(rows).to_pickle(folder / 'data_29f.pkl')

        class FakeAPI:
            LipPipeline = FakePipeline

            @staticmethod
            def whisper_step(videos, root, audio_paths=None, session=None):
                folder = root / videos[0].stem
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'align.json').write_text(json.dumps({'words': sample_words()}))
                (folder / f'{videos[0].stem}.wav').touch()

            @staticmethod
            def mfa_step(*args, **kwargs):
                pass

            @staticmethod
            def talknet_step(*args, **kwargs):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'video.mp4'
            video.write_bytes(b'fake')
            output = root / 'out.pkl'
            with patch.object(prep, 'cut_video'), patch.object(prep, 'video_duration', return_value=8), \
                 patch.object(prep, 'prepare_audio', return_value=root / 'audio.wav'), \
                 patch.object(prep, 'remove_processed_audio'):
                count, parts = prep.preprocess_video(FakeAPI, video, root / 'state', output,
                                                     4, 4, 29, threading.Lock())
                self.assertEqual((count, parts), (8, 4))
                table = pd.read_pickle(output)
                self.assertEqual(table.word_id.tolist(), list(range(8)))
                self.assertAlmostEqual(table.iloc[4]['start'], 4.1)
                self.assertTrue(all(table.video == 'video.mp4'))
                with patch.object(prep, 'cut_video', side_effect=AssertionError('should resume')):
                    self.assertEqual(prep.preprocess_video(FakeAPI, video, root / 'state', output,
                                                          4, 4, 29, threading.Lock()), (8, 4))

    def test_zip_preserves_files_and_cleans_only_after_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'preprocessed'
            work = output / '.work' / 'video'
            work.mkdir(parents=True)
            video = Path(tmp) / 'video.mp4'
            video.write_bytes(b'video')
            fingerprint = prep.source_fingerprint(video, 4, 29)
            table = pd.DataFrame([dict(video='video.mp4', word='hello')])
            data = work / 'data_29f.pkl'
            table.to_pickle(data)
            (work / 'manifest.json').write_text('{}')
            (work / 'parts').mkdir()
            (work / 'parts' / 'clip.json').write_text('[]')
            destination = output / 'video.zip'
            with patch.object(prep, 'write_zip', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    prep.archive_video(work, data, destination, fingerprint, 1, 1)
            self.assertTrue(data.exists())
            prep.archive_video(work, data, destination, fingerprint, 1, 1)
            self.assertFalse(work.exists())
            self.assertTrue(video.exists())
            with zipfile.ZipFile(destination) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn('work/parts/clip.json', archive.namelist())
                self.assertEqual(archive.namelist().count('data_29f.pkl'), 1)
            self.assertEqual(prep.read_archive_summary(destination, fingerprint)['words'], 1)
            pd.testing.assert_frame_equal(prep.read_archived_table(destination), table)
            with self.assertRaises(ValueError):
                prep.read_archive_summary(destination, dict(fingerprint, parts=2))

    def test_keep_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            work = output / '.work' / 'video'
            work.mkdir(parents=True)
            data = work / 'data_29f.pkl'
            pd.DataFrame().to_pickle(data)
            prep.archive_video(work, data, output / 'video.zip', {'frames': 29}, 0, 0,
                               keep_work=True)
            self.assertTrue(data.exists())

    def test_run_archives_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            video = base / 'video.mp4'
            video.write_bytes(b'video')
            api = SimpleNamespace(run=Mock(), setup_talknet=Mock(), kill=Mock(), ensure_drive_mounted=Mock(),
                                  model_path=video, MODEL_URL='unused')
            pipeline = SimpleNamespace(input=base, output=base / 'out', frames=29, find_videos=lambda **kw: [video])

            def fake_process(api, source, root, destination, *args):
                root.mkdir(parents=True)
                pd.DataFrame([dict(video=source.name, word='hello', start=0.1, end=0.5,
                                   real_frames=2, frames=np.zeros((29, 96, 96), dtype=np.uint8))]).to_pickle(destination)
                return 1, 1

            with patch.object(prep, 'preprocess_video', side_effect=fake_process), \
                 patch('lip_run.prepare_batch_audio', side_effect=lambda jobs, *args: jobs):
                self.assertEqual(prep.run_preprocessed(api, pipeline), 0)
            output = pipeline.output / 'preprocessed'
            self.assertTrue((output / 'video.zip').exists())
            self.assertTrue((output / '_combined_dataset_29f.zip').exists())
            self.assertTrue((output / 'progress.csv').exists())
            self.assertTrue((output / 'dataset.csv').exists())
            self.assertTrue((output / 'frames' / 'video' / 'word_000000.npy').exists())
            with patch.object(prep, 'preprocess_video', side_effect=AssertionError('should resume')):
                self.assertEqual(prep.run_preprocessed(api, pipeline), 0)
            self.assertEqual(api.kill.call_count, 2)

    def test_kill_releases_unused_cuda_cache(self):
        import lip_pipeline
        cuda = SimpleNamespace(is_available=Mock(return_value=True), empty_cache=Mock())
        with patch.dict('sys.modules', {'torch': SimpleNamespace(cuda=cuda)}):
            lip_pipeline.kill()
        cuda.empty_cache.assert_called_once()

    def test_drive_check_requires_notebook_mount(self):
        import lip_pipeline
        with patch.object(lip_pipeline, '_drive_is_mounted', return_value=False):
            lip_pipeline.ensure_drive_mounted('/content/videos', '/content/output')
            with self.assertRaisesRegex(RuntimeError, 'Colab notebook cell'):
                lip_pipeline.ensure_drive_mounted('/content/videos', '/content/drive/MyDrive/output')
        with patch.object(lip_pipeline, '_drive_is_mounted', return_value=True):
            lip_pipeline.ensure_drive_mounted('/content/drive/MyDrive/videos', '/content/output')

    def test_duplicate_names_get_distinct_stable_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            videos = [root / 'a' / 'clip.mp4', root / 'b' / 'clip.mp4', root / 'unique.mov']
            keys = prep.video_keys(videos, root)
            self.assertEqual(len(set(keys.values())), 3)
            self.assertEqual(keys[videos[2]], 'unique')
            self.assertEqual(keys, prep.video_keys(list(reversed(videos)), root))

    def test_overlapping_transcription_windows(self):
        from lip_chunks import make_windows, merge_words
        windows = make_windows(120, 60, 2)
        self.assertEqual(windows[0], dict(start=0, end=62, core_start=0, core_end=60))
        self.assertEqual(windows[1], dict(start=58, end=120, core_start=60, core_end=120))
        words = merge_words([
            (windows[0], [dict(word='hello', start=59.5, end=60.1, conf=.9)]),
            (windows[1], [dict(word='hello', start=1.6, end=2.2, conf=.8),
                          dict(word='world', start=3, end=3.5, conf=.9)])])
        self.assertEqual([w['word'] for w in words], ['hello', 'world'])
        self.assertEqual(words[1]['start'], 61)
        jittered = merge_words([
            (windows[0], [dict(word='hello', start=59.5, end=60.3, conf=.9)]),
            (windows[1], [dict(word='hello', start=1.8, end=2.4, conf=.8)])])
        self.assertEqual(len(jittered), 1)
        with self.assertRaises(ValueError):
            make_windows(120, 60, 30)

    def test_transcription_checkpoints_resume(self):
        import wave
        from lip_chunks import transcribe_windows
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'video.mp4'
            video.touch()
            source = root / 'source' / 'video'
            source.mkdir(parents=True)
            with wave.open(str(source / 'video.wav'), 'wb') as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b'\0' * (5 * 16000 * 2))
            model = Mock()
            model.transcribe.return_value = {'segments': [{'words': [
                dict(word='hello', start=.5, end=.8, probability=.9)]}]}
            whisper = SimpleNamespace(load_model=Mock(return_value=model))
            api = SimpleNamespace(kill=Mock())
            with patch.dict('sys.modules', {'whisper': whisper}), patch('lip_chunks.importlib.util.find_spec', return_value=object()):
                transcribe_windows(api, video, root / 'source', root / 'chunks', 2, .25)
                self.assertEqual(model.transcribe.call_count, 3)
                transcribe_windows(api, video, root / 'source', root / 'chunks', 2, .25)
                self.assertEqual(model.transcribe.call_count, 3)
            words = json.loads((source / 'align.json').read_text())['words']
            self.assertEqual(len(words), 3)

    def test_chunked_transcription_feeds_frame_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'video.mp4'
            video.touch()
            api = SimpleNamespace(whisper_step=Mock(), mfa_step=Mock())

            def transcribe(api, video, source_root, chunk_root, seconds, overlap, audio_path=None, session=None):
                self.assertEqual((seconds, overlap), (4, 1))
                source = source_root / video.stem
                source.mkdir(parents=True)
                (source / 'align.json').write_text(json.dumps({'words': sample_words()}))

            def process(api, video, state, index, part, words, frames, lock, *args, **kwargs):
                path = state / f'{index}.pkl'
                pd.DataFrame({'word_id': list(range(part[2], part[3]))}).to_pickle(path)
                return path

            with patch('lip_chunks.transcribe_windows', side_effect=transcribe), \
                 patch.object(prep, 'prepare_audio', return_value=root / 'audio.wav'), \
                 patch.object(prep, 'remove_processed_audio'), \
                 patch.object(prep, 'video_duration', return_value=8), \
                 patch.object(prep, 'process_part', side_effect=process):
                count, parts = prep.preprocess_video(api, video, root / 'work', root / 'data.pkl',
                                                    2, 2, 29, threading.Lock(), 4, 1)
            self.assertEqual((count, parts), (8, 2))
            api.whisper_step.assert_not_called()
            api.mfa_step.assert_called_once()
            self.assertIn('transcription', json.loads((root / 'work' / 'manifest.json').read_text()))


if __name__ == '__main__':
    unittest.main()
