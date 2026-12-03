"""Tests for the motion npz format definition."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from motion_generator import motion_format


def sample(frames=5, joints=3):
    t = np.arange(frames) / 30.0
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1))
    return motion_format.make_motion(t, np.zeros((frames, 3)), quat, np.zeros((frames, joints)),
                                     [f'joint_{i}' for i in range(joints)], {'source': 'test'})


class FormatTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'motion.npz'

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip(self):
        motion = sample()
        motion_format.save(self.path, motion)
        loaded = motion_format.load(self.path)
        self.assertEqual(int(loaded['format_version']), motion_format.FORMAT_VERSION)
        for key in motion_format.FIELDS:
            np.testing.assert_array_equal(loaded[key], motion[key])
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ['motion.npz'])

    def test_refuses_overwrite(self):
        motion_format.save(self.path, sample())
        with self.assertRaises(FileExistsError):
            motion_format.save(self.path, sample())

    def test_rejects_invalid(self):
        cases = {
            'version': lambda m: m.update(format_version=np.asarray(0)),
            'extra field': lambda m: m.update(extra=np.zeros(1)),
            'joint shape': lambda m: m.update(joint_pos=np.zeros((5, 2))),
            'quat norm': lambda m: m.update(root_quat=np.full((5, 4), 0.6)),
            'time order': lambda m: m.update(timestamps=np.zeros(5)),
            'nan': lambda m: m.update(root_pos=np.full((5, 3), np.nan)),
            'duplicate names': lambda m: m.update(joint_names=np.asarray(['a', 'a', 'b'])),
            'metadata type': lambda m: m.update(metadata_json=np.asarray('[1]')),
        }
        for name, corrupt in cases.items():
            with self.subTest(name):
                motion = sample()
                corrupt(motion)
                with self.assertRaises(ValueError):
                    motion_format.validate(motion)


if __name__ == '__main__':
    unittest.main()
