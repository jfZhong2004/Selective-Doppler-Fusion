"""Fixed geometry, conditional-on-A Monte Carlo. No tuning on val."""

import json
from pathlib import Path
import numpy as np
from src.fusion import selective as s


def experiment(N=100000):
    rng = np.random.default_rng(20261225)
    n = 5
    D = np.deg2rad(10)
    theta = np.linspace(-D / 2, D / 2, n)
    t = 2 * np.deg2rad(1) ** 2
    # One possible retained value of split A; sample independent B.
    A = theta.copy()
    gate = s.angular_gate_and_lower_bound(A, t, D, 0.005, 0.05, 0.1)
    U = s.unit_vectors(theta)
    assert 0 < gate["x"] <= np.linalg.eigvalsh(U.T @ U)[0]
    B = theta + rng.normal(0, np.sqrt(t), (N, n))
    Y = np.stack([np.cos(B), np.sin(B)], axis=2) * np.exp(t / 2)
    v = rng.normal(size=(N, 2))
    clean = v @ U.T + rng.normal(0, 0.2, (N, n))
    unif = rng.random(clean.shape)
    sigma = np.full(n, np.sqrt(1.04))
    results = []
    for pi in (0, 1e-6, 0.01, 0.05):
        raw = np.where(unif < pi, -51.8, clean)
        for method in ("raw", "clip", "budget"):
            R = (
                s.gaussian_tail_budget_eq12(4 * sigma, sigma, pi)
                if method == "budget"
                else 0.0
            )
            sol = s.solve_socp_eq17(n, gate["x"], np.eye(2), np.zeros(2), 0.04, t, D, R)
            if sol["positive"]:
                gm, gd = sol["g_m"], sol["g_d"]
                bound = 1 - sol["f"]
            else:
                gm, cost = s.radial_fallback_gain_eq20(
                    n, np.eye(2), np.zeros(2), 0.04, t, D, R
                )
                gd = 0.0
                bound = 1 + cost
            d = raw if method == "raw" else np.clip(raw, -4 * sigma, 4 * sigma)
            avg = d.mean(1, keepdims=True)
            e = gm * avg * Y.mean(1) + gd * np.einsum("nij,ni->nj", Y, d - avg) - v
            mse = e.T @ e / N
            results.append(
                dict(
                    pi=pi,
                    method=method,
                    budget=R,
                    gm=gm,
                    gd=gd,
                    bound=(
                        bound
                        if method == "budget" or (method == "raw" and pi == 0)
                        else None
                    ),
                    lambda_max=np.linalg.eigvalsh(mse)[1],
                    rmse=np.sqrt(np.trace(mse)),
                    outliers=int((unif < pi).sum()),
                )
            )
    return dict(N=N, x=gate["x"], results=results)


if __name__ == "__main__":
    p = Path("outputs/phase2/reliability.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(experiment(), indent=2))
