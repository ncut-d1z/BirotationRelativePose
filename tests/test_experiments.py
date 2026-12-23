import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from numpy.testing import assert_allclose

from birotation.geometry import exp
from experiments.kitti import calibration
from experiments.pairs import read_image, restore, score
from experiments.rotation import homography_rotation
from experiments.synthetic import K, project, scene
from experiments.trajectory import from_relative, trajectory_errors


class EvaluationTests(unittest.TestCase):
    def test_homography_baseline_recovers_rotation(self):
        points = np.random.default_rng(42).uniform(-1, 1, (50, 3)) + [0, 0, 4.0]
        R = exp([0.04, 0.02, -0.1])
        r = homography_rotation(project(points, K), project(points @ R.T, K), K)
        assert_allclose(r, R, atol=2e-6)

    def test_composition_direction(self):
        R = exp([0.02, -0.1, 0.2])
        t = np.array([0.0, 0.0, -1.0])
        pred = from_relative([(R, t)] * 5)
        for i in range(5):
            step = np.linalg.solve(pred[i + 1], pred[i])
            assert_allclose(step[:3, :3], R, atol=1e-14)
            assert_allclose(step[:3, 3], t, atol=1e-14)

    def test_sim3_alignment_and_segments(self):
        est = from_relative(
            [(exp([0.001, 0.005, 0.002]), np.array([0, 0, -1.0]))] * 250
        )
        Q = exp([0.1, 0.05, -0.2])
        truth = est.copy()
        truth[:, :3, 3] = 2 * est[:, :3, 3] @ Q.T + [4.0, -5.0, 7.0]
        truth[:, :3, :3] = Q @ est[:, :3, :3]
        aligned, metrics = trajectory_errors(est, truth)
        assert_allclose(aligned, truth, atol=1e-9)
        self.assertAlmostEqual(metrics["scale"], 2)
        self.assertGreater(metrics["segments"], 0)
        for key in ["ate_m", "rotation_deg_per_100m", "translation_percent"]:
            self.assertLess(metrics[key], 1e-9)

    def test_stereo_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calib.txt"
            path.write_text(
                "P0: 800 0 310 0 0 800 220 0 0 0 1 0\n"
                "P1: 800 0 310 -400 0 800 220 0 0 0 1 0\n"
            )
            left, right, t = calibration(path)
            assert_allclose(left, right)
            assert_allclose(t, [-0.5, 0, 0])

    def test_pixel_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            im = np.arange(128, dtype=np.uint8).reshape(8, 16)
            cv2.imwrite(str(path), im)
            for i in range(4):
                small, M = read_image(path, i, 16)
                y, x = np.nonzero(small == im[3, 9])
                assert_allclose(restore(np.column_stack([x, y]), M), [[9, 3]])

    def test_real_pair_protocol_on_simulated_ground_truth(self):
        p, q, R, t = scene(np.random.default_rng(16), "noise", 0.2)
        results = score(p, q, K, K, R, t)
        self.assertEqual(len(results), 7)
        self.assertLess(max(results["five+bi"]), 2.0)
        self.assertEqual(score(p[:4], q[:4], K, K, R, t), {})


if __name__ == "__main__":
    unittest.main()
