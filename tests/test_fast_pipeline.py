import json
import io
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import lip_preprocess as prep
import lip_run
from lip_models import TalkNetWorker, WhisperSession


class FastPipelineTests(unittest.TestCase):
    def test_one_shot_talknet_worker_closes_after_job(self):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO('LIP_WORKER {"ok": true}\n'), wait=Mock())
        with patch('lip_models.subprocess.Popen', return_value=proc):
            worker = TalkNetWorker('.', persistent=False)
            worker.run('.')
        self.assertIsNone(worker.process)
        proc.wait.assert_called_once()

    def test_whisper_session_reuses_and_offloads(self):
        model = Mock()
        session = WhisperSession(reuse=True)
        with patch.object(session, '_load', return_value=model) as load:
            with session.use():
                session.transcribe('first.wav')
            with session.use():
                session.transcribe('second.wav')
            load.assert_called_once()
        self.assertEqual([c.args[0] for c in model.to.call_args_list], ['cpu', 'cuda', 'cpu'])
        session.close()

    def test_mfa_batches_and_keeps_failed_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            jobs = [dict(id=f'v{i}', video=output / f'v{i}.mp4', root=output / '.work' / f'v{i}',
                         audio=output / 'audio' / f'v{i}.wav') for i in range(2)]
            api = SimpleNamespace(mfa_step=Mock())
            with patch('lip_run.prep.transcribe_video'), patch('lip_run.remove_processed_audio') as remove:
                lip_run.align_batch(jobs, api, output, dict(seconds=60, overlap=2), None, threading.Lock())
            api.mfa_step.assert_called_once()
            self.assertEqual(len(api.mfa_step.call_args.args[0]), 2)
            self.assertEqual(remove.call_count, 2)
            self.assertTrue(all((j['root'] / 'alignment_complete.json').exists() for j in jobs))

    def test_small_async_output_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'video.mp4'
            video.write_bytes(b'video')
            api = SimpleNamespace(run=Mock(), setup_talknet=Mock(), kill=Mock(), ensure_drive_mounted=Mock(),
                                  model_path=video, MODEL_URL='unused')
            pipeline = SimpleNamespace(input=root, output=root / 'out', frames=29,
                                       find_videos=lambda **kw: [video])
            def process(api, video, work, data, *args):
                work.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([dict(word='blue', start=0.1, end=0.5, real_frames=2,
                                   frames=np.zeros((29, 96, 96), dtype=np.uint8))]).to_pickle(data)
                return 1, 1
            with patch('lip_run.in_colab', return_value=False), \
                 patch('lip_run.prepare_batch_audio', side_effect=lambda jobs, *args: jobs), \
                 patch.object(prep, 'preprocess_video', side_effect=process):
                self.assertEqual(lip_run.run_pipeline(api, pipeline, output_style='small', async_stages=True), 0)
            output = pipeline.output / 'preprocessed'
            self.assertTrue((output / 'dataset.csv').exists())
            self.assertTrue((output / 'frames' / 'video' / 'word_000000.npy').exists())
            self.assertFalse((output / 'video.zip').exists())
            with patch.object(prep, 'preprocess_video', side_effect=AssertionError('must resume')):
                self.assertEqual(lip_run.run_pipeline(api, pipeline, output_style='small'), 0)

    def test_async_rejected_in_colab(self):
        with patch('lip_run.in_colab', return_value=True):
            with self.assertRaises(ValueError):
                lip_run.run_pipeline(None, None, async_stages=True)

    def test_whole_video_pass_assigns_timestamp_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            video = base / 'video.mp4'
            video.write_bytes(b'video')
            root = base / 'preprocessed' / '.work' / 'video'
            source = prep.alignment_source(root, video)
            source.mkdir(parents=True)
            words = [dict(word=f'w{i}', start=i + .1, end=i + .5, mfa_start=i + .1, mfa_end=i + .5)
                     for i in range(4)]
            (source / 'align.json').write_text(json.dumps(dict(words=words)))
            # State normally exists before the alignment is written.
            prep.atomic_json(root / 'manifest.json', prep.source_fingerprint(video, 2, 29, video_frames_once=True))
            def process(api, video, root, index, part, words, frames, lock, worker, whole, crop_mode='mouth'):
                self.assertTrue(whole)
                path = root / 'result.pkl'
                pd.DataFrame([dict(word_id=i, start=w['start'], end=w['end'])
                              for i, w in enumerate(words)]).to_pickle(path)
                return path
            with patch.object(prep, 'video_duration', return_value=4), \
                 patch.object(prep, 'process_part', side_effect=process) as part:
                count, parts = prep.preprocess_video(None, video, root, base / 'out.pkl', 2, 2, 29,
                                                     threading.Lock(), video_frames_once=True)
            part.assert_called_once()
            self.assertEqual((count, parts), (4, 2))
            self.assertEqual(pd.read_pickle(base / 'out.pkl')['part'].tolist(), [0, 0, 1, 1])
