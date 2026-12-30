"""Selective Doppler v3.0. Reduced Eq. 17 is solved numerically, with a feasibility check."""

from __future__ import annotations

import math

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import ncx2, norm


# ---------------------------------------------------------------------------
# Helpers: angle unwrapping & unit vectors
# ---------------------------------------------------------------------------


def unwrap_angles_around_center(
    angles: np.ndarray, center_angle: Optional[float] = None
) -> np.ndarray:
    """Unwrap angles continuously around circular mean (or provided center_angle)."""
    angles = np.asarray(angles, dtype=np.float64).ravel()
    if angles.size == 0:
        return angles
    if center_angle is None:
        c = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    else:
        c = float(center_angle)
    diff = np.arctan2(np.sin(angles - c), np.cos(angles - c))
    return c + diff


def unit_vectors(angles: np.ndarray) -> np.ndarray:
    """Return (n, 2) matrix with rows (cos(a_i), sin(a_i))."""
    angles = np.asarray(angles, dtype=np.float64).ravel()
    return np.column_stack([np.cos(angles), np.sin(angles)])


# ---------------------------------------------------------------------------
# Eq. (3), (4), (5), (6): Geometry constants, Gaussian splitting, Gate & L
# ---------------------------------------------------------------------------


def geometry_constants(n: int, D: float) -> Dict[str, float]:
    """Compute D-dependent constants c_D, C, S_*, s_*, rho."""
    D = float(np.clip(D, 1e-6, math.pi - 1e-6))
    c_D = (math.sin(D) / D) ** 2
    C = math.cos(0.5 * D) ** 2
    one_minus_C = math.sin(0.5 * D) ** 2  # numerically stable 1 - C
    S_star = n * one_minus_C
    s_star = math.sqrt(n) * one_minus_C
    rho = max(C, 0.5)
    return {
        "D": D,
        "c_D": c_D,
        "C": C,
        "S_star": S_star,
        "s_star": s_star,
        "rho": rho,
    }


def gaussian_split(
    phi: np.ndarray,
    s: float,
    tau: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Eq. (4): A = phi + tau * xi, B = phi - tau^{-1} * xi, xi ~ N(0, s^2 I_n)."""
    phi = np.asarray(phi, dtype=np.float64).ravel()
    xi = rng.normal(0.0, s, size=phi.shape)
    A = phi + tau * xi
    B = phi - (1.0 / tau) * xi
    t_A = (s**2) * (1.0 + tau**2)
    t_B = (s**2) * (1.0 + 1.0 / (tau**2))
    return A, B, t_A, t_B


def angular_gate_and_lower_bound(
    A: np.ndarray,
    t_A: float,
    D: float,
    ell: float,
    alpha: float,
    delta: float,
) -> Dict[str, float]:
    """
    Eq. (5) & Proposition 1 Eq. (6):
      T = ||H A||^2 / t_A
      h = F^{-1}_{nu, ell/(c_D t_A)}(1 - alpha)
      L = c_D t_A * inf { k >= 0 : (F_{nu,k}(T) - F_{nu,k}(h)) / (1 - F_{nu,k}(h)) <= 1 - delta }
    Uses logsf for numerical stability even at large T.
    """
    A = np.asarray(A, dtype=np.float64).ravel()
    n = A.size
    nu = n - 1
    gc = geometry_constants(n, D)
    c_D = gc["c_D"]
    S_star = gc["S_star"]

    A_centered = A - np.mean(A)
    T = float(np.dot(A_centered, A_centered) / t_A)
    nc_h = ell / (c_D * t_A)
    h = float(ncx2.ppf(1.0 - alpha, df=nu, nc=nc_h))
    passed = bool(T > h)

    L = 0.0
    if passed:
        # Condition: 1 - sf(T)/sf(h) <= 1 - delta  <=>  logsf(T) - logsf(h) >= log(delta)
        log_delta = math.log(delta)

        def g_val(k: float) -> float:
            # Returns logsf(T; nu, k) - logsf(h; nu, k) - log(delta).
            # Strictly increasing in k (since sf(T)/sf(h) increases with k).
            ls_T = float(ncx2.logsf(T, df=nu, nc=k))
            ls_h = float(ncx2.logsf(h, df=nu, nc=k))
            if not math.isfinite(ls_T) or not math.isfinite(ls_h):
                # Fallback via direct cdf when in left tail (both sf ~ 1)
                c_T = float(ncx2.cdf(T, df=nu, nc=k))
                c_h = float(ncx2.cdf(h, df=nu, nc=k))
                if c_h >= 1.0:
                    return 1.0
                ratio = max(1e-300, (1.0 - c_T) / max(1e-300, 1.0 - c_h))
                return math.log(ratio) - log_delta
            return (ls_T - ls_h) - log_delta

        if g_val(0.0) >= 0.0:
            L = 0.0
        else:
            # Bracket upper k_hi where g_val(k_hi) >= 0
            k_hi = max(1.0, T - nu)
            while g_val(k_hi) < 0.0 and k_hi < 1e7:
                k_hi *= 2.0
            if g_val(k_hi) >= 0.0:
                k_star = float(
                    brentq(g_val, 0.0, k_hi, xtol=1e-11, rtol=1e-11, maxiter=200)
                )
                L = c_D * t_A * k_star
            else:
                L = 0.0

    x_cap = min(L, S_star, 0.5 * n) if passed else 0.0
    return {
        "T": T,
        "h": h,
        "passed": passed,
        "L": L,
        "x": x_cap,
        **gc,
    }


# ---------------------------------------------------------------------------
# Eq. (7)-(14): Debiased Two-Channel Statistics, beta(g), D_g, B(g)
# ---------------------------------------------------------------------------


def debiased_two_channel_matrices(B: np.ndarray, t_B: float) -> Dict[str, np.ndarray]:
    """Eq. (7): y_i, C_i, Q_hat, G_d_hat."""
    B = np.asarray(B, dtype=np.float64).ravel()
    n = B.size
    a = math.exp(-0.5 * t_B)
    b = math.exp(-2.0 * t_B)
    c = 0.5 * (1.0 - b)

    H_mat = unit_vectors(B)  # (n, 2)
    Y = H_mat / a
    y_bar = np.mean(Y, axis=0)  # (2,)

    # C_i = (h_i h_i^T - c I_2) / b
    sum_hh = H_mat.T @ H_mat
    sum_C = (sum_hh - n * c * np.eye(2)) / b
    sum_yy = Y.T @ Y
    Q_hat = np.outer(y_bar, y_bar) + (sum_C - sum_yy) / (n**2)
    G_d_hat = sum_C - n * Q_hat

    return {
        "Y": Y,
        "y_bar": y_bar,
        "Q_hat": Q_hat,
        "G_d_hat": G_d_hat,
    }


def compute_noise_terms(
    g_m: float,
    g_d: float,
    n: int,
    p: float,
    p_0: float,
    r: float,
    norm_m_sq: float,
    t_B: float,
    S_star: float,
    R_budget: float,
) -> Tuple[float, float, float]:
    """
    Compute clean angular-noise upper bound beta(g) (Lemma 1),
    clipping innovation perturbation D_g (Eq. 13), and total B(g) (Eq. 14).
    """
    sinh_t = math.sinh(t_B)
    zeta = math.expm1(t_B)  # e^t - 1
    psi = 0.25 * math.expm1(4.0 * t_B) - math.sinh(2.0 * t_B) + sinh_t
    varphi = zeta * sinh_t + sinh_t * sinh_t

    A_g_sq = (g_m * g_m) / n + S_star * (g_d * g_d)
    A_g = math.sqrt(max(0.0, A_g_sq))
    j_val = g_m / (n * n) + (1.0 - 1.0 / n) * g_d
    l_val = g_d - g_m / n

    term_pr = (
        p * A_g_sq + r * ((g_m * g_m) / (n * n) + (n - 1.0) * (g_d * g_d))
    ) * sinh_t
    term_m = norm_m_sq * (
        (math.sqrt(max(0.0, n * psi)) * j_val + math.sqrt(max(0.0, sinh_t)) * A_g) ** 2
        + (1.0 - 1.0 / n) * varphi * (l_val * l_val)
    )
    beta_g = max(0.0, term_pr + term_m)

    if R_budget <= 0.0:
        D_g = 0.0
        B_g = beta_g
    else:
        inner_D = (g_m * g_m) / n * (1.0 + zeta / n) + (g_d * g_d) * (
            S_star + (n - 1.0) * zeta
        )
        D_g = R_budget * math.sqrt(max(0.0, inner_D))
        B_g = (math.sqrt(beta_g) + D_g) ** 2 + 2.0 * D_g / math.sqrt(p_0)

    return beta_g, D_g, B_g


# ---------------------------------------------------------------------------
# Eq. (15)-(17), Theorem 2, Proposition 2: Reduced-SOCP Solver
# ---------------------------------------------------------------------------


def optimal_w_given_g(
    g_m: float,
    g_d: float,
    n: int,
    K: np.ndarray,
    C: float,
    S_star: float,
    c_0: float,
    T_P: float,
    B_g: float,
    tol: float = 1e-13,
) -> Optional[Tuple[float, float, float]]:
    """
    Given fixed g = (g_m, g_d) >= 0, analytically find exact optimal w = (w_m, w_d)
    maximizing H(w) = w_m w_d / (S_* w_d + C w_m) subject to:
      (1) diag(2g - w) >= diag(g) K diag(g)  [Eq. (15)]
      (2) w_m >= 0, w_d >= 0, w_d >= w_m / n
      (3) c_0 w_m >= T_P B(g)
    Returns (w_m, w_d, H(w)) if feasible, else None.
    """
    if g_m < -tol or g_d < -tol:
        return None
    g_m = max(0.0, float(g_m))
    g_d = max(0.0, float(g_d))

    r1 = 2.0 * g_m - K[0, 0] * g_m * g_m
    r2 = 2.0 * g_d - K[1, 1] * g_d * g_d
    c12 = K[0, 1] * g_m * g_d
    w_min = (T_P * B_g / c_0) if c_0 > 0.0 else float("inf")

    if r1 < -tol or r2 < -tol:
        return None
    r1 = max(0.0, r1)
    r2 = max(0.0, r2)

    if r1 * r2 + tol < c12 * c12:
        return None

    # Handle degenerate boundary g_m == 0 or g_d == 0
    if c12 <= 1e-15:
        w_m = r1
        w_d = r2
        if w_m < w_min - tol:
            return None
        if w_d < w_m / n - tol:
            # Reduce w_m to n * w_d if still >= w_min
            w_m = min(w_m, n * w_d)
            if w_m < w_min - tol:
                return None
        H_val = (
            (w_m * w_d) / (S_star * w_d + C * w_m) if (w_m > 0.0 and w_d > 0.0) else 0.0
        )
        return w_m, w_d, H_val

    # Non-degenerate: u = r1 - w_m > 0, w_d(u) = r2 - c12^2 / u
    # Feasibility interval for u:
    # (a) w_m >= max(0, w_min)  =>  u <= r1 - max(0, w_min)
    u_hi = r1 - max(0.0, w_min)
    if u_hi <= 0.0:
        return None

    # (b) w_d >= 0  =>  u >= c12^2 / r2
    u_lo_d0 = (c12 * c12) / r2 if r2 > 0.0 else float("inf")

    # (c) w_d >= w_m / n  <=>  u^2 + (n r2 - r1) u - n c12^2 >= 0
    b_quad = n * r2 - r1
    disc = b_quad * b_quad + 4.0 * n * c12 * c12
    u_lo_ratio = 0.5 * (-b_quad + math.sqrt(max(0.0, disc)))

    u_lo = max(u_lo_d0, u_lo_ratio, 1e-15)
    if u_lo > u_hi + tol:
        return None
    if u_lo > u_hi:
        u_lo = u_hi

    # Exact unconstrained minimizer of C / w_d(u) + S_* / w_m(u):
    sqS = math.sqrt(S_star)
    sqC = math.sqrt(C)
    u_unc = (sqS * c12 * c12 + sqC * c12 * r1) / (sqS * r2 + sqC * c12)
    u_opt = float(np.clip(u_unc, u_lo, u_hi))

    w_m = max(0.0, r1 - u_opt)
    w_d = max(0.0, r2 - (c12 * c12) / u_opt)
    H_val = (w_m * w_d) / (S_star * w_d + C * w_m) if (w_m > 0.0 and w_d > 0.0) else 0.0
    return w_m, w_d, H_val


def verify_eq17_feasibility(
    g_m: float,
    g_d: float,
    w_m: float,
    w_d: float,
    n: int,
    K: np.ndarray,
    c_0: float,
    T_P: float,
    B_g: float,
    tol: float = 1e-9,
) -> bool:
    """Explicit numerical feasibility verification of Eq. (15) & Eq. (17) (Theorem 3 discipline)."""
    if g_m < -tol or g_d < -tol or w_m < -tol or w_d < -tol:
        return False
    if w_d < w_m / n - tol:
        return False
    if c_0 * w_m < T_P * B_g - tol:
        return False
    # Check 2x2 PSD matrix M = diag(2g - w) - diag(g) K diag(g)
    M = np.diag([2.0 * g_m - w_m, 2.0 * g_d - w_d]) - np.diag([g_m, g_d]) @ K @ np.diag(
        [g_m, g_d]
    )
    eigs = np.linalg.eigvalsh(0.5 * (M + M.T))
    return bool(eigs[0] >= -tol)


def check_proposition2_positive_condition(
    x: float,
    n: int,
    p_0: float,
    C: float,
    S_star: float,
    rho: float,
    c_0: float,
    T_P: float,
    t_B: float,
    R_budget: float,
) -> bool:
    """
    Proposition 2 Eq. (18): Exact necessary & sufficient condition for f* > 0.
    Checks whether there exists ratio kappa = d_d / d_m >= 1/n with:
      rho * x * H(2, 2*kappa) > 2 * D_{(1, kappa)} / sqrt(p_0)
      2 * c_0 > 2 * T_P * D_{(1, kappa)} / sqrt(p_0)
    """
    if x <= 0.0:
        return False
    if R_budget <= 0.0:
        return True
    zeta = math.expm1(t_B)
    # Eq. 18 second inequality bounds kappa from above. On this interval
    # the first signal/noise ratio has derivative sign C*a - S_star*b*kappa^3.
    a = (1.0 + zeta / n) / n
    b = S_star + (n - 1) * zeta
    lo = 1.0 / n
    cap = (c_0 * math.sqrt(p_0) / (T_P * R_budget)) ** 2
    if cap <= a + b * lo**2:
        return False
    hi = math.sqrt((cap - a) / b)
    k = min(hi, max(lo, (C * a / (S_star * b)) ** (1 / 3)))
    # At the excluded upper endpoint, strict positivity persists by continuity.
    return rho * x * k / (S_star * k + C) > R_budget * math.sqrt((a + b * k * k) / p_0)


def solve_socp_eq17(
    n: int,
    x: float,
    P: np.ndarray,
    m: np.ndarray,
    r: float,
    t_B: float,
    D: float,
    R_budget: float = 0.0,
) -> Dict[str, float]:
    """
    Numerical solver for Eq. (17) exploiting analytical elimination of w^*(g) and
    strict concavity of F(g) = rho * x * H(w^*(g)) - B(g) on the compact 2D box
    [0, 2/K_11] x [0, 2/K_22].
    """
    P = np.asarray(P, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64).ravel()
    eigs_P = np.linalg.eigvalsh(0.5 * (P + P.T))
    p_0 = float(eigs_P[0])
    p = float(eigs_P[-1])
    T_P = float(np.trace(P @ P))
    norm_m_sq = float(np.dot(m, m))

    gc = geometry_constants(n, D)
    C, S_star, s_star, rho = gc["C"], gc["S_star"], gc["s_star"], gc["rho"]
    c_0 = (p_0**2) * C

    K = np.array(
        [
            [p + r / n, p * s_star],
            [p * s_star, p * S_star + r],
        ],
        dtype=np.float64,
    )

    zero_res = {
        "g_m": 0.0,
        "g_d": 0.0,
        "w_m": 0.0,
        "w_d": 0.0,
        "f": 0.0,
        "B_g": 0.0,
        "beta_g": 0.0,
        "D_g": 0.0,
        "feasible": True,
        "positive": False,
        "prop2_possible": False,
    }

    if x <= 0.0:
        return zero_res

    prop2_ok = check_proposition2_positive_condition(
        x, n, p_0, C, S_star, rho, c_0, T_P, t_B, R_budget
    )
    if not prop2_ok:
        return zero_res

    g_m_max = 2.0 / K[0, 0]
    g_d_max = 2.0 / K[1, 1]

    def eval_g(
        gm: float, gd: float
    ) -> Tuple[float, Optional[Tuple[float, float, float, float, float, float]]]:
        if gm <= 0.0 or gd <= 0.0 or gm >= g_m_max or gd >= g_d_max:
            return -1e9, None
        beta_g, D_g, B_g = compute_noise_terms(
            gm, gd, n, p, p_0, r, norm_m_sq, t_B, S_star, R_budget
        )
        w_res = optimal_w_given_g(gm, gd, n, K, C, S_star, c_0, T_P, B_g)
        if w_res is None:
            return -1e9, None
        w_m, w_d, H_val = w_res
        f_val = rho * x * H_val - B_g
        return f_val, (w_m, w_d, H_val, beta_g, D_g, B_g)

    # Stage 1: Coarse 2D grid scan to locate the feasible basin
    best_f = 0.0
    best_pt = (0.0, 0.0)
    best_aux = None

    gm_grid = np.concatenate(
        [
            np.geomspace(1e-4 * g_m_max, 0.05 * g_m_max, 4),
            np.linspace(0.10 * g_m_max, 0.92 * g_m_max, 8),
        ]
    )
    gd_grid = np.concatenate(
        [
            np.geomspace(1e-4 * g_d_max, 0.05 * g_d_max, 4),
            np.linspace(0.10 * g_d_max, 0.92 * g_d_max, 8),
        ]
    )

    for gm in gm_grid:
        for gd in gd_grid:
            fv, aux = eval_g(gm, gd)
            if fv > best_f:
                best_f = fv
                best_pt = (float(gm), float(gd))
                best_aux = aux

    # Also test small-step ray along Proposition 2 direction when optimum is near origin
    if best_aux is None:
        for kap in [1.0 / n, 1.0, 5.0, 20.0, 100.0]:
            for eps in np.geomspace(1e-7, 1e-1, 12):
                gm = eps
                gd = eps * kap
                fv, aux = eval_g(gm, gd)
                if fv > best_f:
                    best_f = fv
                    best_pt = (float(gm), float(gd))
                    best_aux = aux

    if best_aux is None or best_f <= 0.0:
        zero_res["prop2_possible"] = prop2_ok
        return zero_res

    # Stage 2: High-precision Nelder-Mead refinement in normalized coordinates (u1 = gm/g_m_max, u2 = gd/g_d_max)
    def neg_obj(u: np.ndarray) -> float:
        gm = u[0] * g_m_max
        gd = u[1] * g_d_max
        fv, _ = eval_g(gm, gd)
        if fv <= -1e8:
            pen = 0.0
            if u[0] <= 0.0:
                pen += 1e3 * (-u[0] + 1e-3)
            if u[1] <= 0.0:
                pen += 1e3 * (-u[1] + 1e-3)
            if u[0] >= 1.0:
                pen += 1e3 * (u[0] - 1.0 + 1e-3)
            if u[1] >= 1.0:
                pen += 1e3 * (u[1] - 1.0 + 1e-3)
            return 1e4 + pen
        return -fv

    u0 = np.array([best_pt[0] / g_m_max, best_pt[1] / g_d_max], dtype=np.float64)
    res_nm = minimize(
        neg_obj,
        u0,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 350},
    )
    cand_pts = [u0, res_nm.x]

    for u in cand_pts:
        gm = float(u[0] * g_m_max)
        gd = float(u[1] * g_d_max)
        fv, aux = eval_g(gm, gd)
        if aux is not None and fv > best_f:
            w_m, w_d, H_val, beta_g, D_g, B_g = aux
            if verify_eq17_feasibility(gm, gd, w_m, w_d, n, K, c_0, T_P, B_g):
                best_f = fv
                best_pt = (gm, gd)
                best_aux = aux

    if best_aux is None or best_f <= 0.0:
        zero_res["prop2_possible"] = prop2_ok
        return zero_res

    w_m, w_d, H_val, beta_g, D_g, B_g = best_aux
    gm, gd = best_pt
    # Final strict feasibility audit (Theorem 3 discipline)
    if not verify_eq17_feasibility(gm, gd, w_m, w_d, n, K, c_0, T_P, B_g, tol=1e-9):
        zero_res["prop2_possible"] = prop2_ok
        return zero_res

    return {
        "g_m": gm,
        "g_d": gd,
        "w_m": w_m,
        "w_d": w_d,
        "f": best_f,
        "B_g": B_g,
        "beta_g": beta_g,
        "D_g": D_g,
        "feasible": True,
        "positive": True,
        "prop2_possible": prop2_ok,
    }


def radial_fallback_gain_eq20(
    n: int,
    P: np.ndarray,
    m: np.ndarray,
    r: float,
    t_B: float,
    D: float,
    R_budget: float = 0.0,
) -> Tuple[float, float]:
    """
    Eq. (20) unified radial-only fallback gain a = [c_0 - T_P D_1 / sqrt(p_0)]_+ / (c_0 K_11 + T_P B_1).
    Returns (a, B(a, 0)).
    """
    P = np.asarray(P, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64).ravel()
    eigs_P = np.linalg.eigvalsh(0.5 * (P + P.T))
    p_0 = float(eigs_P[0])
    p = float(eigs_P[-1])
    T_P = float(np.trace(P @ P))
    norm_m_sq = float(np.dot(m, m))

    gc = geometry_constants(n, D)
    C, S_star = gc["C"], gc["S_star"]
    c_0 = (p_0**2) * C
    K_11 = p + r / n

    beta_1, D_1, _ = compute_noise_terms(
        1.0, 0.0, n, p, p_0, r, norm_m_sq, t_B, S_star, R_budget
    )
    B_1 = (math.sqrt(beta_1) + D_1) ** 2
    num = max(0.0, c_0 - T_P * D_1 / math.sqrt(p_0))
    den = c_0 * K_11 + T_P * B_1
    a = num / den if den > 0.0 else 0.0
    _, _, B_a0 = compute_noise_terms(
        a, 0.0, n, p, p_0, r, norm_m_sq, t_B, S_star, R_budget
    )
    return a, B_a0


# ---------------------------------------------------------------------------
# Huber clipping helpers & Budget R Eq. (12)
# ---------------------------------------------------------------------------


def huber_clip_doppler(
    d: np.ndarray,
    angles_for_center: np.ndarray,
    m: np.ndarray,
    P: np.ndarray,
    r: float,
    k_sigma: float = 3.0,
    k_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build clipping center b_i = u(A_i)^T m and half-width
    k_i = min(k_sigma * sqrt(u(A_i)^T P u(A_i) + r), k_max) (if k_max is set),
    strictly functions of A, prior (m, P), and fixed constants (Section 4 compliant).
    Returns (d_H, b, k, clipped_mask).
    """
    U_A = unit_vectors(angles_for_center)
    b = U_A @ m
    pred_var = np.einsum("ij,jk,ik->i", U_A, P, U_A) + r
    k = k_sigma * np.sqrt(np.maximum(pred_var, 1e-8))
    if k_max is not None:
        k = np.minimum(k, float(k_max))
    resid = d - b
    clipped_mask = np.abs(resid) > k
    d_H = b + np.clip(resid, -k, k)
    return d_H, b, k, clipped_mask


def gaussian_tail_budget_eq12(
    k: np.ndarray,
    sigma: np.ndarray,
    pi_rate: float,
) -> float:
    """
    Eq. (12) + Section 8.1 Gaussian tail upper bound:
      u_i^tail <= sqrt(4 * sigma_i^2 * phi_N(k_i / sigma_i) / (k_i / sigma_i)^3)
      R = sqrt( sum_i (u_i^tail + 2 * k_i * sqrt(pi_i))^2 )
    """
    k = np.asarray(k, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    z = np.maximum(k / np.maximum(sigma, 1e-9), 1e-6)
    u_tail = np.sqrt(4.0 * (sigma**2) * norm.pdf(z) / (z**3))
    terms = u_tail + 2.0 * k * math.sqrt(max(0.0, pi_rate))
    return float(np.sqrt(np.sum(terms**2)))
