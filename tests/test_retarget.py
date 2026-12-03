"""Offline tests for the numpy parts of retargeting: conversion, resampling, checks, resume."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from motion_generator import motion_format, retarget

def yaw_quat_wxyz(angles):
    return np.stack([np.cos(angles / 2), 0 * angles, 0 * angles, np.sin(angles / 2)], axis=1)


class QuaternionTest(unittest.TestCase):
    def test_xyzw_to_wxyz(self):
        np.testing.assert_array_equal(retarget.xyzw_to_wxyz(np.array([[1, 2, 3, 4]])), [[4, 1, 2, 3]])

    def test_continuity_flips_signs(self):
        q = yaw_quat_wxyz(np.linspace(0, 1, 5))
        flipped = q * np.array([1, -1, -1, 1, -1])[:, None]
        out = retarget.continuous_quaternions(flipped)
        np.testing.assert_allclose(out, q * (1 if out[0, 0] > 0 else -1))
        self.assertTrue((np.einsum('ij,ij->i', out[1:], out[:-1]) > 0).all())

    def test_slerp_midpoint_and_endpoints(self):
        q0, q1 = yaw_quat_wxyz(np.array([0.0])), yaw_quat_wxyz(np.array([1.0]))
        np.testing.assert_allclose(retarget.slerp(q0, q1, [0.5]), yaw_quat_wxyz(np.array([0.5])), atol=1e-12)
        np.testing.assert_allclose(retarget.slerp(q0, q1, [0.0]), q0, atol=1e-12)
        np.testing.assert_allclose(retarget.slerp(q0, -q1, [1.0]), q1, atol=1e-12)  # takes the short path


class ResampleTest(unittest.TestCase):
    def test_120_to_50_fps(self):
        n = 121  # exactly one second at 120 fps
        t = np.arange(n) / 120
        root_pos = np.stack([t, 2 * t, 0 * t + 0.8], axis=1)
        joints = np.stack([np.sin(t), t], axis=1)
        times, pos, quat, jp = retarget.resample(root_pos, yaw_quat_wxyz(t), joints, 120.0, 50.0)
        np.testing.assert_allclose(times, np.arange(50) / 50)  # BeyondMimic: end point excluded
        np.testing.assert_allclose(pos[:, 0], times, atol=1e-12)  # linear signals are reproduced exactly
        np.testing.assert_allclose(jp[:, 1], times, atol=1e-12)
        np.testing.assert_allclose(quat, yaw_quat_wxyz(times), atol=1e-9)  # constant-rate yaw is exact
        np.testing.assert_allclose(jp[:, 0], np.sin(times), atol=1e-4)

    def test_sample_interpolates_and_clamps(self):
        times = np.arange(5) / 50
        motion = {'timestamps': times, 'root_pos': np.stack([times, 0 * times, 0 * times + 0.8], axis=1),
                  'root_quat': yaw_quat_wxyz(times), 'joint_pos': np.stack([2 * times], axis=1)}
        pos, quat, joints = retarget.sample(motion, 0.03)
        np.testing.assert_allclose(pos, [0.03, 0, 0.8], atol=1e-12)
        np.testing.assert_allclose(quat, yaw_quat_wxyz(np.array([0.03]))[0], atol=1e-12)
        np.testing.assert_allclose(joints, [0.06], atol=1e-12)
        np.testing.assert_allclose(retarget.sample(motion, 9.0)[0], motion['root_pos'][-1])
        np.testing.assert_allclose(retarget.sample(motion, -1.0)[2], motion['joint_pos'][0])

    def test_times_stay_inside_source(self):
        times = retarget.output_times(100, 120.0, 50.0)
        self.assertLess(times[-1], 99 / 120)
        self.assertEqual(len(times), 42)


class CheckTest(unittest.TestCase):
    def arrays(self):
        return (np.arange(3) / 50, np.zeros((3, 3)), yaw_quat_wxyz(np.zeros(3)), np.zeros((3, 2)))

    def test_clean_motion_accepted(self):
        self.assertEqual(retarget.rejection_reasons(np.tile([0, 0, 0, 1.0], (3, 1)), self.arrays()), [])

    def test_non_finite_rejected(self):
        arrays = self.arrays()
        arrays[3][1, 0] = np.inf
        self.assertEqual(retarget.rejection_reasons(np.tile([0, 0, 0, 1.0], (3, 1)), arrays), ['non-finite values'])

    def test_non_unit_quaternion_rejected(self):
        raw_quat = np.tile([0, 0, 0, 1.0], (3, 1))
        raw_quat[2] *= 1.01
        self.assertEqual(retarget.rejection_reasons(raw_quat, self.arrays()),
                         ['root quaternion is not unit length'])

    def test_max_joint_speed_is_recorded(self):
        joint_pos = np.zeros((10, 2))
        joint_pos[6:, 1] = 0.9  # 0.9 rad in one 20 ms frame
        stats = retarget.motion_stats(np.arange(10) / 50, joint_pos, ['a', 'b'])
        self.assertAlmostEqual(stats.pop('max_joint_speed_rad_s'), 45.0, places=9)
        self.assertEqual(stats, {'frames': 10, 'max_joint_speed_joint': 'b', 'max_joint_speed_frame': 5})


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.entries = [{'name': n, 'sha256': f'sha-{n}'} for n in ['a', 'b', 'c', 'd', 'e']]

    def tearDown(self):
        self.tmp.cleanup()

    def write_npz(self, name, source_sha, config_sha):
        metadata = {'source': {'sha256': source_sha}, 'robot': {'config_sha256': config_sha}}
        motion = motion_format.make_motion(np.arange(2) / 50, np.zeros((2, 3)), np.tile([1.0, 0, 0, 0], (2, 1)),
                                           np.zeros((2, 1)), ['j'], metadata)
        motion_format.save(self.out / retarget.NPZ_DIR / f'{name}.npz', motion)

    def test_plan(self):
        self.write_npz('a', 'sha-a', 'cfg')          # finished
        self.write_npz('b', 'sha-b', 'old-cfg')      # stale: never overwritten
        records = [{'name': 'c', 'status': 'rejected', 'source_sha256': 'sha-c', 'config_sha256': 'cfg'},
                   {'name': 'd', 'status': 'rejected', 'source_sha256': 'sha-d', 'config_sha256': 'old-cfg'},
                   {'name': 'e', 'status': 'failed', 'source_sha256': 'sha-e', 'config_sha256': 'cfg'}]
        (self.out / retarget.OUT_INDEX_NAME).write_text(''.join(json.dumps(r) + '\n' for r in records))
        todo, done, blocked = retarget.plan(self.entries, self.out, 'cfg')
        self.assertEqual([e['name'] for e in todo], ['d', 'e'])
        self.assertEqual(sorted(done), ['a', 'c'])
        self.assertEqual(blocked, ['b'])

    def test_corrupt_npz_is_blocked_not_overwritten(self):
        path = self.out / retarget.NPZ_DIR / 'a.npz'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'not an npz')
        _, _, blocked = retarget.plan(self.entries[:1], self.out, 'cfg')
        self.assertEqual(blocked, ['a'])
        self.assertEqual(path.read_bytes(), b'not an npz')


if __name__ == '__main__':
    unittest.main()
