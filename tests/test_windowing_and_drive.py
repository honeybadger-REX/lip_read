import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import lip_drive
import lip_pipeline
import lip_preprocess as prep
import lip_run
from lip_export import export_frames


class WindowingTests(unittest.TestCase):
    def test_expand_word_frames_centers_short_word(self):
        good = [20, 21, 22, 23, 24]  # 5 frames
        selected, c0, c1 = lip_pipeline.expand_word_frames(good, 29, 0, 100)
        self.assertEqual(len(selected), 29)
        self.assertEqual(selected[c0:c1], good)
        self.assertEqual(c0, 12)
        self.assertEqual(c1, 17)
        self.assertEqual(selected, list(range(8, 37)))

    def test_expand_word_frames_borrows_near_start_and_end(self):
        # Near start of video
        good_start = [1, 2, 3]
        sel, c0, c1 = lip_pipeline.expand_word_frames(good_start, 10, 0, 50)
        self.assertEqual(len(sel), 10)
        self.assertEqual(sel[c0:c1], good_start)
        self.assertEqual(sel, list(range(0, 10)))

        # Near end of video
        good_end = [47, 48, 49]
        sel, c0, c1 = lip_pipeline.expand_word_frames(good_end, 10, 0, 50)
        self.assertEqual(len(sel), 10)
        self.assertEqual(sel[c0:c1], good_end)
        self.assertEqual(sel, list(range(41, 51)))

    def test_expand_word_frames_short_video_keeps_all_real_frames(self):
        good = [2, 3, 4]
        sel, c0, c1 = lip_pipeline.expand_word_frames(good, 29, 0, 7)
        self.assertEqual(sel, list(range(0, 8)))
        self.assertEqual(sel[c0:c1], good)

    def test_fit_frames_samples_long_clip_evenly_keeping_endpoints(self):
        clip = np.arange(50, dtype=np.uint8).reshape(50, 1, 1)
        out, real = lip_pipeline.fit_frames(clip, 29)
        self.assertEqual(out.shape, (29, 1, 1))
        self.assertEqual(real, 29)
        self.assertEqual(int(out[0, 0, 0]), 0)
        self.assertEqual(int(out[-1, 0, 0]), 49)
        # Strictly increasing across the whole clip
        self.assertTrue(np.all(np.diff(out[:, 0, 0]) > 0))

    def test_fit_frames_centers_fallback_when_under_target(self):
        clip = np.full((5, 2, 2), 77, dtype=np.uint8)
        out, real = lip_pipeline.fit_frames(clip, 11)
        self.assertEqual(out.shape, (11, 2, 2))
        self.assertEqual(real, 5)
        self.assertTrue(np.all(out[:3] == 0))
        self.assertTrue(np.all(out[3:8] == 77))
        self.assertTrue(np.all(out[8:] == 0))

    def test_crop_word_checks_visibility_on_core_slice_only(self):
        frames = [np.zeros((64, 64), dtype=np.uint8) for _ in range(10)]
        # Context frames (0..3, 7..9) have no face detected; core (4..6) all detected.
        points = [None] * 4 + [(32.0, 32.0, 12.0)] * 3 + [None] * 3
        crops, boxes = lip_pipeline.crop_word(frames, points, core_slice=(4, 7))
        self.assertIsNotNone(crops)
        self.assertEqual(crops.shape, (10, 96, 96))
        self.assertEqual(len(boxes), 10)
        # Without core_slice it rejects because only 3/10 have landmarks.
        self.assertEqual(lip_pipeline.crop_word(frames, points), (None, None))


class DriveSyncTests(unittest.TestCase):
    def _make_export(self, root, video_id, fingerprint, num_words=2):
        rows = [
            dict(word=f'w{i}', start=float(i), end=float(i) + 0.5,
                 real_frames=29, frames=np.full((29, 96, 96), i + 1, dtype=np.uint8))
            for i in range(num_words)
        ]
        export_frames(pd.DataFrame(rows), root, video_id, fingerprint)

    def test_sync_video_to_drive_atomic_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            local = base / 'local'
            drive = base / 'drive'
            fp = dict(source='a.mp4', frames=29, format_version=2)
            self._make_export(local, 'vid1', fp, num_words=2)
            meta = dict(fingerprint=fp, words=2, parts=1)

            lip_drive.sync_video_to_drive(local, drive, 'vid1', completion_meta=meta)
            self.assertTrue(lip_drive.is_video_done_in_drive(drive, 'vid1', fp, 'small'))
            self.assertTrue((drive / 'frames' / 'vid1' / 'word_000000.npy').is_file())
            self.assertTrue((drive / 'frames' / 'vid1' / 'word_000001.npy').is_file())
            self.assertTrue((drive / 'frames' / 'vid1' / 'index.csv').is_file())
            self.assertTrue((drive / 'frames' / 'vid1' / 'manifest.json').is_file())
            # No leftover temp dirs
            self.assertFalse(any(p.name.startswith('.tmp-') for p in (drive / 'frames').iterdir()))
            # Second call is a safe idempotent no-op
            lip_drive.sync_video_to_drive(local, drive, 'vid1', completion_meta=meta)

    def test_pipeline_syncs_per_video_and_skips_failed_metadata_on_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            v_ok = base / 'ok.mp4'
            v_bad = base / 'bad.mp4'
            v_ok.write_bytes(b'ok')
            v_bad.write_bytes(b'bad')
            drive = base / 'drive'
            api = SimpleNamespace(run=Mock(), setup_talknet=Mock(), kill=Mock(),
                                  ensure_drive_mounted=Mock(), model_path=v_ok, MODEL_URL='unused')
            pipeline = SimpleNamespace(input=base, output=base / 'local', frames=29,
                                       find_videos=lambda **kw: [v_ok, v_bad])

            def fake_process(api, video, work, data, *args):
                if video.name == 'bad.mp4':
                    raise RuntimeError('boom')
                work.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([dict(word='hello', start=0.1, end=0.5, real_frames=29,
                                   frames=np.zeros((29, 96, 96), dtype=np.uint8))]).to_pickle(data)
                return 1, 1

            with patch('lip_run.prepare_batch_audio', side_effect=lambda jobs, *args: jobs), \
                 patch.object(prep, 'preprocess_video', side_effect=fake_process):
                failures = lip_run.run_pipeline(api, pipeline, output_style='small', drive_dir=drive)

            self.assertEqual(failures, 1)
            drive_out = drive / 'preprocessed'
            self.assertTrue((drive_out / 'frames' / 'ok' / 'word_000000.npy').is_file())
            self.assertFalse((drive_out / 'frames' / 'bad').exists())
            with (drive_out / 'dataset.csv').open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['video_id'] for r in rows], ['ok'])
            with (drive_out / 'progress.csv').open(newline='', encoding='utf-8') as f:
                prog = list(csv.DictReader(f))
            self.assertEqual([r['video'] for r in prog], ['ok'])
            self.assertEqual([r['status'] for r in prog], ['complete'])

            # Re-running skips 'ok' because it is already verified on Drive
            called = []
            def fake_process_retry(api, video, work, data, *args):
                called.append(video.name)
                raise RuntimeError('still failing')

            with patch('lip_run.prepare_batch_audio', side_effect=lambda jobs, *args: jobs), \
                 patch.object(prep, 'preprocess_video', side_effect=fake_process_retry):
                lip_run.run_pipeline(api, pipeline, output_style='small', drive_dir=drive)
            self.assertEqual(called, ['bad.mp4'])

    def test_no_drive_metadata_written_if_all_videos_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            v_bad = base / 'bad.mp4'
            v_bad.write_bytes(b'bad')
            drive = base / 'drive'
            api = SimpleNamespace(run=Mock(), setup_talknet=Mock(), kill=Mock(),
                                  ensure_drive_mounted=Mock(), model_path=v_bad, MODEL_URL='unused')
            pipeline = SimpleNamespace(input=base, output=base / 'local', frames=29,
                                       find_videos=lambda **kw: [v_bad])

            with patch('lip_run.prepare_batch_audio', side_effect=lambda jobs, *args: jobs), \
                 patch.object(prep, 'preprocess_video', side_effect=RuntimeError('boom')):
                failures = lip_run.run_pipeline(api, pipeline, output_style='small', drive_dir=drive)

            self.assertEqual(failures, 1)
            drive_out = drive / 'preprocessed'
            self.assertFalse((drive_out / 'dataset.csv').exists())
            self.assertFalse((drive_out / 'progress.csv').exists())
            self.assertFalse((drive_out / 'frames').exists())

    def test_async_rejected_in_kaggle(self):
        with patch('lip_run.in_colab', return_value=False), \
             patch('lip_run.in_kaggle', return_value=True):
            with self.assertRaisesRegex(ValueError, 'Kaggle'):
                lip_run.run_pipeline(None, None, async_stages=True)

    def test_in_kaggle_detects_env(self):
        with patch.dict('os.environ', {'KAGGLE_KERNEL_RUN_TYPE': 'Interactive'}, clear=False):
            self.assertTrue(lip_run.in_kaggle())


class CropModeTests(unittest.TestCase):
    def test_face_and_full_modes_skip_mediapipe_and_reuse_faces_npz(self):
        import zipfile
        import io
        for mode, shape in (('face', (224, 224)), ('full', (120, 160))):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                clip = np.full((10, *shape), 42, dtype=np.uint8)
                with zipfile.ZipFile(folder / 'faces.npz', 'w') as npz:
                    buf = io.BytesIO()
                    np.save(buf, clip)
                    npz.writestr('word_00000.npy', buf.getvalue())
                (folder / 'align_clean.json').write_text(json.dumps({
                    'video': 'v.mp4',
                    'words': [{'word': 'hello', 'start': 0.1, 'end': 0.5, 'clip': 'word_00000'}],
                }), encoding='utf-8')
                pipe = lip_pipeline.LipPipeline(tmp, tmp, frames_per_word=29, crop_mode=mode)
                pipe.crop_step(folder)
                self.assertTrue((folder / 'mouth.json').is_file())
                self.assertFalse((folder / 'mouth.npz').exists())
                pipe.build_table(folder)
                table = pd.read_pickle(folder / 'data_29f.pkl')
                self.assertEqual(len(table), 1)
                self.assertEqual(tuple(table.iloc[0]['frames'].shape), (29, *shape))
                self.assertEqual(int(table.iloc[0]['real_frames']), 10)
                out = folder / 'exported'
                fp = dict(source='v.mp4', frames=29, crop_mode=mode)
                export_frames(table, out, 'v', fp,
                              expected_shape=lip_pipeline._expected_frame_shape(mode))
                saved = np.load(out / 'frames' / 'v' / 'word_000000.npy')
                self.assertEqual(saved.shape, (29, *shape))

    def test_fingerprint_distinguishes_crop_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = Path(tmp) / 'v.mp4'
            v.write_bytes(b'x')
            fp_mouth = prep.source_fingerprint(v, 4, 29, crop_mode='mouth')
            fp_face = prep.source_fingerprint(v, 4, 29, crop_mode='face')
            fp_full = prep.source_fingerprint(v, 4, 29, crop_mode='full')
            self.assertNotIn('crop_mode', fp_mouth)
            self.assertEqual(fp_face['crop_mode'], 'face')
            self.assertEqual(fp_full['crop_mode'], 'full')
            self.assertNotEqual(fp_face, fp_full)
            self.assertNotEqual(fp_mouth, fp_face)

    def test_export_frames_enforces_expected_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = pd.DataFrame([dict(word='hi', start=0.0, end=0.5, real_frames=5,
                                       frames=np.zeros((5, 224, 224), dtype=np.uint8))])
            with self.assertRaises(ValueError):
                export_frames(table, tmp, 'v', {'k': 1}, expected_shape=(96, 96))
            export_frames(table, tmp, 'v', {'k': 1}, expected_shape=(224, 224))
            self.assertTrue((Path(tmp) / 'frames' / 'v' / 'word_000000.npy').is_file())


class PerformanceOptimizationTests(unittest.TestCase):
    def test_sample_indices_preserves_start_and_end(self):
        idx = lip_pipeline.sample_indices(50, 29)
        self.assertEqual(len(idx), 29)
        self.assertEqual(int(idx[0]), 0)
        self.assertEqual(int(idx[-1]), 49)
        self.assertTrue(np.all(np.diff(idx) > 0))
        self.assertEqual(lip_pipeline.sample_indices(10, 1).tolist(), [5])

    def test_whisper_session_nested_use_offloads_once(self):
        from lip_models import WhisperSession
        model = Mock()
        session = WhisperSession(reuse=True)
        with patch.object(session, '_load', return_value=model) as load:
            with session.use():
                with session.use():
                    session.transcribe('a.wav')
                with session.use():
                    session.transcribe('b.wav')
            load.assert_called_once()
        self.assertEqual([c.args[0] for c in model.to.call_args_list], ['cpu'])

    def test_drive_csv_writer_updates_incrementally_from_local_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            local = base / 'local'
            drive = base / 'drive'
            for vid, word in (('v1', 'hello'), ('v2', 'world')):
                table = pd.DataFrame([dict(word=word, start=0.0, end=0.5, real_frames=5,
                                           frames=np.zeros((5, 96, 96), dtype=np.uint8))])
                export_frames(table, local, vid, dict(vid=vid))
            writer = lip_drive.DriveCsvWriter(drive)
            writer.append_video(local, 'v1')
            writer.append_video(local, 'v2')
            with (drive / 'dataset.csv').open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r['video_id'], r['label']) for r in rows], [('v1', 'hello'), ('v2', 'world')])

    def test_skip_completed_ignores_fingerprint_mismatch_on_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            v_done = base / 'done.mp4'
            v_new = base / 'new.mp4'
            v_done.write_bytes(b'done')
            v_new.write_bytes(b'new')
            drive = base / 'drive'
            drive_out = drive / 'preprocessed'
            # Simulate an older export with a totally different fingerprint/signature.
            old_fp = dict(source='/old/path/done.mp4', frames=29, parts=4, format_version=1)
            old_table = pd.DataFrame([dict(word='hi', start=0.0, end=0.5, real_frames=29,
                                           frames=np.zeros((29, 224, 224), dtype=np.uint8))])
            export_frames(old_table, drive_out, 'done', old_fp, expected_shape=(224, 224))
            (drive_out / '.completed').mkdir(parents=True, exist_ok=True)
            (drive_out / '.completed' / 'done.json').write_text(
                json.dumps(dict(fingerprint=old_fp, words=1, parts=4)), encoding='utf-8')

            api = SimpleNamespace(run=Mock(), setup_talknet=Mock(), kill=Mock(),
                                  ensure_drive_mounted=Mock(), model_path=v_new, MODEL_URL='unused')
            pipeline = SimpleNamespace(input=base, output=base / 'local', frames=29,
                                       find_videos=lambda **kw: [v_done, v_new])
            called = []

            def fake_process(api, video, work, data, *args, **kwargs):
                called.append(video.name)
                work.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([dict(word='yo', start=0.1, end=0.4, real_frames=29,
                                   frames=np.zeros((29, 224, 224), dtype=np.uint8))]).to_pickle(data)
                return 1, 1

            with patch('lip_run.prepare_batch_audio', side_effect=lambda jobs, *args: jobs), \
                 patch.object(prep, 'preprocess_video', side_effect=fake_process):
                failures = lip_run.run_pipeline(
                    api, pipeline, output_style='small', drive_dir=drive,
                    crop_mode='face', video_frames_once=True, parts=1, skip_completed=True
                )
            self.assertEqual(failures, 0)
            self.assertEqual(called, ['new.mp4'])
            self.assertTrue((drive_out / 'frames' / 'new' / 'word_000000.npy').is_file())


if __name__ == '__main__':
    unittest.main()
