import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lip_export import export_frames, frame_export_exists, write_dataset_csv


class ExportTests(unittest.TestCase):
    def test_relative_paths_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            frames = np.arange(3 * 96 * 96, dtype=np.uint8).reshape(3, 96, 96)
            table = pd.DataFrame([dict(word='blue', start=1.2, end=1.6, real_frames=2,
                                       frames=frames, source_path='/machine/private/video.mp4')])
            fingerprint = dict(source='/machine/private/video.mp4', frames=3)
            export_frames(table, out, 'video', fingerprint)
            self.assertTrue(frame_export_exists(out, 'video', fingerprint))
            export_frames(table, out, 'video', fingerprint)
            with write_dataset_csv(out).open(newline='', encoding='utf-8') as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row['frame_path'], 'frames/video/word_000000.npy')
            self.assertEqual(row['label'], 'blue')
            self.assertNotIn('/machine/', str(row))
            np.testing.assert_array_equal(np.load(out / row['frame_path']), frames)
            with self.assertRaises(ValueError):
                frame_export_exists(out, 'video', dict(frames=4))
