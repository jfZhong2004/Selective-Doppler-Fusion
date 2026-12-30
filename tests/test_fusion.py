import unittest
from pathlib import Path
import numpy as np
import yaml
from scipy.stats import ncx2
from src.fusion import selective as s
from src.fusion.update import doppler_step_with_cov, schur_4x4_cov_update

cfg = yaml.safe_load(Path("configs/vod.yaml").read_text())["fusion"]


class FusionTests(unittest.TestCase):
    def test_paper_example(self):
        sigma = np.full(5, np.sqrt(1.04))
        R = s.gaussian_tail_budget_eq12(4 * sigma, sigma, 1e-6)
        self.assertAlmostEqual(R, 0.02484, places=5)
        D = np.deg2rad(10)
        S = s.geometry_constants(5, D)["S_star"]
        t = 2 * np.deg2rad(1) ** 2
        beta, delta, cost = s.compute_noise_terms(0.2, 2, 5, 1, 1, 0.04, 0, t, S, R)
        np.testing.assert_allclose(
            [beta, delta, cost], [0.00049, 0.01023, 0.02151], atol=1e-5
        )
        sol = s.solve_socp_eq17(5, 0.015, np.eye(2), np.zeros(2), 0.04, t, D, R)
        self.assertGreater(sol["f"], 0.01796)
        sol = s.solve_socp_eq17(5, 0.015, np.eye(2), np.zeros(2), 0.04, t, D, 0.055)
        # The paper's illustration fixes ratio 10. The optimizer can rotate to ~5.
        self.assertTrue(sol["positive"])
        self.assertGreater(sol["f"], 1e-4)
        sol = s.solve_socp_eq17(5, 0.015, np.eye(2), np.zeros(2), 0.04, t, D, 0.058)
        self.assertFalse(sol["positive"])

    def test_split_and_gate(self):
        phi = np.linspace(-0.15, 0.15, 10)
        a, b, t, u = s.gaussian_split(phi, 0.01, 1.5, np.random.default_rng(3))
        np.testing.assert_allclose((a + 2.25 * b) / 3.25, phi, atol=1e-14)
        self.assertAlmostEqual(t / u, 2.25)
        g = s.angular_gate_and_lower_bound(a, t, 0.4, 0.005, 0.05, 0.1)
        k = g["L"] / g["c_D"] / t
        self.assertGreater(k, 0)
        self.assertAlmostEqual(ncx2.sf(g["T"], 9, k) / ncx2.sf(g["h"], 9, k), 0.1)
        m = s.debiased_two_channel_matrices(phi, 0)
        U = s.unit_vectors(phi)
        np.testing.assert_allclose(m["G_d_hat"], np.cov(U.T, ddof=0) * 10, atol=1e-12)

    def test_constant_speed(self):
        for mode in ("B_cl", "C1_cl", "C2_cl"):
            x, P, _ = doppler_step_with_cov(
                mode,
                [0, 0, 9, 0],
                np.eye(4),
                np.zeros(20),
                np.full(20, 9),
                0.3,
                np.random.default_rng(0),
                cfg,
            )
            self.assertAlmostEqual(x[2], 9)
            self.assertGreaterEqual(P[2, 2], 0.05)

    def test_schur(self):
        A = np.arange(16).reshape(4, 4) / 10
        S = np.eye(4) + A @ A.T
        J = np.linalg.solve(S[2:, 2:], S[2:, :]).T
        P = 0.4 * np.eye(2)
        out = schur_4x4_cov_update(S, P)
        np.testing.assert_allclose(out, S - J @ (S[2:, 2:] - P) @ J.T)
        np.linalg.cholesky(out)

    def test_fallback_and_socp(self):
        for n in (0, 1, 12):
            for pi in (None, 0, 0.01):
                x, P, status = doppler_step_with_cov(
                    "T3b_full",
                    np.zeros(4),
                    np.eye(4),
                    np.linspace(-0.22, 0.22, n),
                    np.full(n, -51.8),
                    0.5,
                    np.random.default_rng(42),
                    cfg,
                    audit_pi=pi,
                )
                np.linalg.cholesky(P)
                if n == 12 and pi is None:
                    self.assertEqual(status, "socp_2ch")
                if n == 1 and pi is not None:
                    self.assertGreaterEqual(P[2, 2], 1)
                if n == 0:
                    np.testing.assert_equal(x, np.zeros(4))
        a, B = s.radial_fallback_gain_eq20(1, np.eye(2), np.zeros(2), 0.1, 0, 0.3)
        self.assertAlmostEqual(a, 1 / 1.1)
        self.assertEqual(B, 0)
