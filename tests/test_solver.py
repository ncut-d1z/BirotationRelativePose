import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from birotation import WEIGHTS, PoseError, estimate
from birotation.geometry import calibrated, depth_votes, exp, frame
from birotation.metrics import auc, errors
from birotation.solver import linearize
from experiments.synthetic import K, project, scene


class BirotationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.R = exp([0.03, -0.05, 0.08])
        self.X = self.rng.uniform(-2, 2, (120, 3)) + [0, 0, 6]
        self.p = project(self.X, K)
        self.K2 = np.array([[530.0, 0, 318], [0, 540.0, 242], [0, 0, 1.0]])

    def test_frames_include_parallel_and_oblique_cases(self):
        for t in [*np.eye(3), np.array([-0.3, 0.2, 0.1])]:
            for i in range(3):
                r1, r2 = frame(self.R, t, i)
                for r in (r1, r2):
                    assert_allclose(r.T @ r, np.eye(3), atol=1e-14)
                    self.assertAlmostEqual(np.linalg.det(r), 1)
                assert_allclose(r2.T @ r1, self.R, atol=1e-14)
                assert_allclose(-r2[i], t / np.linalg.norm(t), atol=1e-14)

    def test_axis_residuals_agree_modulo_pi_at_common_initial_pose(self):
        a, b = self.rng.normal(size=(2, 100, 3))
        t = np.array([-0.31, 0.77, 0.15])
        angles = []
        for i in range(3):
            r1, r2 = frame(self.R, t, i)
            e, _, mask = linearize(a @ r1.T, b @ r2.T, i)
            self.assertTrue(mask.all())
            # Reflection changes the sign, principal branches add multiples of pi.
            angles.append(np.abs(np.sin(e)))
        for v in angles[1:]:
            assert_allclose(v, angles[0], atol=1e-13)

    def test_left_jacobian_all_columns(self):
        a, b = self.rng.uniform(0.25, 1, (2, 30, 3))
        for kind in ("angle", "ratio"):
            for i in range(3):
                _, jac, _ = linearize(a, b, i, kind)
                for col, h in enumerate(1e-6 * np.eye(6)):

                    def residual(d, i=i, kind=kind):
                        return linearize(a @ exp(d[:3]).T, b @ exp(d[3:]).T, i, kind)[0]

                    numeric = (residual(h) - residual(-h)) / 2e-6
                    assert_allclose(jac[:, col], numeric, atol=2e-8)

    def test_invalid_pole_and_principal_branch(self):
        p = np.array([[0, 0, 1], [1, 1, -1], [0.0, 1.0, 0.0]])
        e, _, mask = linearize(p, p * np.array([-1, 1, 1]), 2)
        self.assertFalse(mask[0])
        self.assertAlmostEqual(e[1], np.pi / 2)
        self.assertTrue(np.isfinite(e).all())

    def test_axis_signs_and_epipolar_constraint(self):
        for i in range(3):
            for sign in (-1, 1):
                t = np.eye(3)[i] * sign
                q = project(self.X @ self.R.T + t, self.K2)
                for check in (False, True):
                    fit = estimate(
                        self.p,
                        q,
                        K,
                        self.K2,
                        initial=(self.R, -t),
                        axes="XYZ"[i],
                        check_four=check,
                    )
                    assert_allclose(fit.t, t, atol=1e-12)
                    assert_allclose(fit.R, self.R, atol=1e-12)
                    x = calibrated(self.p, K)
                    y = calibrated(q, self.K2)
                    assert_allclose(np.sum((x @ fit.E.T) * y, axis=1), 0, atol=1e-12)

    def test_twisted_pair(self):
        t = np.array([-1.0, 0.0, 0.0])
        q = project(self.X @ self.R.T + t, K)
        twisted = np.diag([1, -1, -1]) @ self.R
        pose = estimate(self.p, q, K, initial=(twisted, t), check_four=True, axes="X")
        assert_allclose(pose.R, self.R, atol=1e-12)
        assert_allclose(pose.t, t, atol=1e-12)

    def test_depths_and_parallel_rays(self):
        u = calibrated(self.p, K) @ self.R.T
        t = np.array([0.2, -0.4, -0.01])
        v = calibrated(project(self.X @ self.R.T + t, K), K)
        assert_allclose(depth_votes(u, v, t), 1)
        assert_allclose(depth_votes(u, v, -t), -1)
        assert_allclose(depth_votes(u, u, t), 0)

    def test_different_intrinsics_initializers(self):
        t = np.array([0.32, 0.16, -0.1])
        q = project(self.X @ self.R.T + t, self.K2)
        for method in ("five", "magsac", "eight"):
            pose = estimate(self.p, q, K, self.K2, method=method)
            er, et = errors(pose.R, pose.t, self.R, t)
            self.assertLess(er, 0.01)
            self.assertLess(et, 0.05)

    def test_refine_perturbed_pose(self):
        t = np.array([0.4, 0.15, -0.06])
        q = project(self.X @ self.R.T + t, K)
        init = exp([0.008, -0.005, 0.014]) @ self.R, t + [0.01, -0.02, 0.04]
        for beta in WEIGHTS.values():
            fit = estimate(self.p, q, K, initial=init, beta=beta)
            er, et = errors(fit.R, fit.t, self.R, t)
            self.assertLess(er, 0.05)
            self.assertLess(et, 0.4)
            self.assertGreater(fit.best.steps, 0)
            self.assertEqual(len(fit.fits), 3)
            costs = [f.cost * w for f, w in zip(fit.fits, beta)]
            self.assertEqual(fit.axis, "XYZ"[np.argmin(costs)])

    def test_exact_rotation(self):
        q = project(self.X @ self.R.T, K)
        fit = estimate(self.p, q, K, initial=(self.R, [1, 0, 0]))
        self.assertIsNone(fit.t)
        self.assertIsNone(fit.E)
        assert_allclose(fit.R, self.R, atol=1e-12)

    def test_exact_rotation_without_a_prior(self):
        for R in (self.R, np.eye(3)):
            q = project(self.X @ R.T, self.K2)
            fit = estimate(self.p, q, K, self.K2)
            self.assertIsNone(fit.t)
            self.assertIsNone(fit.t_init)
            self.assertIsNone(fit.E)
            assert_allclose(fit.R, R, atol=1e-12)

    def test_outliers_and_iteration_limit(self):
        p, q, R, t = scene(self.rng, "outliers", 0.2)
        fit = estimate(p, q, K)
        er, et = errors(fit.R, fit.t, R, t)
        self.assertLess(er, 0.3)
        self.assertLess(et, 1.0)
        self.assertEqual(fit.best.mask.sum(), 150)
        limited = estimate(p, q, K, max_steps=1, initial=(np.eye(3), t))
        self.assertTrue(all(f.steps <= 1 for f in limited.fits))

    def test_bad_input(self):
        q = project(self.X @ self.R.T, K)
        for kw in [
            {"alpha": 0.0},
            {"initial": (self.R, [0, 0, 0])},
            {"initial": (-self.R, [0, 0, 1])},
            {"beta": (1, 2)},
            {"axes": "W"},
        ]:
            with self.assertRaises(ValueError):
                estimate(self.p, q, K, **kw)
        with self.assertRaises(ValueError):
            estimate(self.p[:4], q[:4], K)
        with self.assertRaises(PoseError):
            estimate(self.p, q * 0, K)

    def test_signed_orientation_and_auc(self):
        x = np.array([1.0, 0.0, 0.0])
        self.assertEqual(errors(self.R, x, self.R, -x)[1], 180)
        self.assertEqual(auc([0, np.inf])["auc5"], 50)
        self.assertAlmostEqual(auc([0.5], (1,))["auc1"], 75)

    def test_cli(self):
        path = Path(__file__).resolve().parents[1]
        s = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "birotation",
                "examples/matches.csv",
                "examples/camera.json",
            ],
            cwd=path,
        )
        out = json.loads(s)
        self.assertEqual(set(out["fits"]), set("XYZ"))
        self.assertAlmostEqual(np.linalg.norm(out["t"]), 1.0)


if __name__ == "__main__":
    unittest.main()
