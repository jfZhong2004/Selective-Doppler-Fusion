"""ADR-003 closed-loop update. audit_pi selects the Gaussian single-step bound."""

import math
from typing import Tuple
import numpy as np
from .selective import (
    gaussian_tail_budget_eq12,
    angular_gate_and_lower_bound,
    debiased_two_channel_matrices,
    gaussian_split,
    geometry_constants,
    huber_clip_doppler,
    radial_fallback_gain_eq20,
    solve_socp_eq17,
    unit_vectors,
)

MODES = (
    "A_open",
    "B_cl",
    "C1_cl",
    "C2_cl",
    "T1_frozen",
    "T2_semi",
    "T3b_full",
    "T3a_schur",
    "T3c_d1cl",
    "T3b_rad",
)


def clamp_spd_2x2(
    M: np.ndarray, floor: float, ceil_mat: np.ndarray | None = None
) -> np.ndarray:
    """Symmetrize and clamp eigenvalues of 2x2 matrix safely above floor (and optionally <= ceil_mat in Loewner sense via scaling)."""
    M = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M)
    vals = np.maximum(vals, floor)
    out = vecs @ np.diag(vals) @ vecs.T
    if ceil_mat is not None:
        # Ensure out <= ceil_mat by checking eigvals of (ceil_mat - out)
        diff = 0.5 * ((ceil_mat - out) + (ceil_mat - out).T)
        if np.linalg.eigvalsh(diff)[0] < -1e-9:
            return 0.5 * (ceil_mat + ceil_mat.T)
    return 0.5 * (out + out.T)


def schur_4x4_cov_update(Sigma: np.ndarray, P_v_post: np.ndarray) -> np.ndarray:
    """
    Exact Schur-complement 4x4 covariance congruence update:
      Sigma^+ = Sigma - [P_pv; P] P^{-1} (P - P_v_post) P^{-1} [P_vp, P]
    Guaranteed SPD whenever Sigma > 0 and P_v_post > 0.
    """
    Sigma = 0.5 * (Sigma + Sigma.T)
    P_pp = Sigma[:2, :2]
    P_pv = Sigma[:2, 2:4]
    P_v = Sigma[2:4, 2:4]
    J = P_pv @ np.linalg.inv(P_v)
    S_p = P_pp - J @ P_pv.T
    S_p = 0.5 * (S_p + S_p.T)
    # Assemble exact block congruence form [S_p + J P_v^+ J^T, J P_v^+; P_v^+ J^T, P_v^+]
    out = np.zeros((4, 4), dtype=np.float64)
    out[:2, :2] = S_p + J @ P_v_post @ J.T
    out[:2, 2:4] = J @ P_v_post
    out[2:4, :2] = P_v_post @ J.T
    out[2:4, 2:4] = P_v_post
    return 0.5 * (out + out.T)


def doppler_step_with_cov(
    mode: str,
    x_4d: np.ndarray,
    Sigma_4d: np.ndarray,
    phi: np.ndarray,
    d: np.ndarray,
    D_box: float,
    rng: np.random.Generator,
    cfg: dict,
    *,
    audit_pi: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Execute one Doppler velocity update step and return (x_new_4d, Sigma_new_4d, status).
    """
    if mode not in MODES or (audit_pi is not None and mode != "T3b_full"):
        raise ValueError(mode)
    if audit_pi is not None and not 0 <= audit_pi <= 1:
        raise ValueError("invalid contamination probability")
    phi, d = np.asarray(phi, float), np.asarray(d, float)
    if phi.ndim != 1 or phi.shape != d.shape or not np.isfinite([phi, d]).all():
        raise ValueError("expected finite paired radar vectors")
    x_4d = np.asarray(x_4d, dtype=np.float64).ravel().copy()
    Sigma_4d = 0.5 * (
        np.asarray(Sigma_4d, dtype=np.float64)
        + np.asarray(Sigma_4d, dtype=np.float64).T
    )
    n_pts = int(phi.size)
    if n_pts == 0 or mode == "A_open":
        return x_4d, Sigma_4d, "no_upd"

    m = x_4d[2:4].copy()
    P = Sigma_4d[2:4, 2:4].copy()
    P_pv = Sigma_4d[:2, 2:4].copy()
    s_rad = math.radians(cfg["s_deg"])

    # Generate shared Gaussian split for n >= 2
    sp = (
        gaussian_split(phi, s_rad, cfg["tau"], rng)
        if n_pts >= 2 or audit_pi is not None
        else None
    )
    ang_h = sp[0] if sp is not None else phi

    if mode == "B_cl":
        U = unit_vectors(phi)
        P_inv = np.linalg.inv(P)
        Info = P_inv + (U.T @ U) / cfg["r_dop"]
        P_v_post = clamp_spd_2x2(np.linalg.inv(Info), floor=cfg["min_vel_var"])
        v_hat = np.linalg.solve(Info, P_inv @ m + (U.T @ d) / cfg["r_dop"])
        J = P_pv @ P_inv
        x_new = x_4d.copy()
        x_new[:2] = x_4d[:2] + J @ (v_hat - m)
        x_new[2:4] = v_hat
        return x_new, schur_4x4_cov_update(Sigma_4d, P_v_post), "kf"

    if mode == "C1_cl":
        d_H, _, _, _ = huber_clip_doppler(
            d, ang_h, m, P, cfg["r_dop"], k_sigma=cfg["k_sigma"], k_max=cfg["k_max"]
        )
        U = unit_vectors(phi)
        P_inv = np.linalg.inv(P)
        Info = P_inv + (U.T @ U) / cfg["r_dop"]
        P_v_post = clamp_spd_2x2(np.linalg.inv(Info), floor=cfg["min_vel_var"])
        v_hat = np.linalg.solve(Info, P_inv @ m + (U.T @ d_H) / cfg["r_dop"])
        J = P_pv @ P_inv
        x_new = x_4d.copy()
        x_new[:2] = x_4d[:2] + J @ (v_hat - m)
        x_new[2:4] = v_hat
        return x_new, schur_4x4_cov_update(Sigma_4d, P_v_post), "huber_kf"

    if mode == "C2_cl":
        U = unit_vectors(phi)
        P_inv = np.linalg.inv(P)
        v = m.copy()
        sig_r = math.sqrt(cfg["r_dop"])
        w = np.ones(n_pts)
        for _ in range(8):
            res = (d - U @ v) / sig_r
            ar = np.abs(res)
            w = np.where(ar <= 1.5, 1.0, 1.5 / np.maximum(ar, 1e-9))
            Info = P_inv + (U.T * (w / cfg["r_dop"])) @ U
            v_new = np.linalg.solve(Info, P_inv @ m + (U.T * (w / cfg["r_dop"])) @ d)
            if np.linalg.norm(v_new - v) < 1e-7:
                v = v_new
                break
            v = v_new
        Info = P_inv + (U.T * (w / cfg["r_dop"])) @ U
        P_v_post = clamp_spd_2x2(np.linalg.inv(Info), floor=cfg["min_vel_var"])
        J = P_pv @ P_inv
        x_new = x_4d.copy()
        x_new[:2] = x_4d[:2] + J @ (v - m)
        x_new[2:4] = v
        return x_new, schur_4x4_cov_update(Sigma_4d, P_v_post), "irls"

    # Selective v3.0 modes: T1_frozen, T2_semi, T3a_schur, T3b_full, T3c_d1cl
    is_d1 = mode == "T3c_d1cl"
    d_H, b, k, _ = huber_clip_doppler(
        d, ang_h, m, P, cfg["r_dop"], k_sigma=cfg["k_sigma"], k_max=cfg["k_max"]
    )

    # Single-step audit only. For clean Gaussian residuals the unknown mean
    # offset is at most ||m|| + |b_i|. Distance to the clipping interval is
    # 1-Lipschitz, so add this offset in L2 before aggregating over rows.
    budget = 0.0
    if audit_pi is not None:
        sigma = np.full_like(k, math.sqrt(np.linalg.eigvalsh(P)[-1] + cfg["r_dop"]))
        budget = gaussian_tail_budget_eq12(k, sigma, audit_pi)
        budget += np.linalg.norm(np.linalg.norm(m) + np.abs(b))

    if n_pts == 1:
        if is_d1:
            return x_4d, Sigma_4d, "n1_zero"
        t_1 = sp[3] if sp else s_rad * s_rad
        a_rad, B_a0 = radial_fallback_gain_eq20(
            1, P, m, cfg["r_dop"], t_1, D_box, R_budget=budget
        )
        mats = debiased_two_channel_matrices(sp[1] if sp else phi, t_1)
        z_g = a_rad * (mats["y_bar"] * float(d_H[0]) - mats["Q_hat"] @ m)
        v_hat = m + P @ z_g
        # Engineering approximation for n=1
        gc = geometry_constants(1, D_box)
        p_max = float(np.linalg.eigvalsh(P)[-1])
        K_11 = p_max + cfg["r_dop"]
        w_m_rad = max(0.0, 2.0 * a_rad - K_11 * a_rad * a_rad)
        u_a = unit_vectors(phi)[0]
        Q_a = np.outer(u_a, u_a)
        P_v_post = clamp_spd_2x2(
            P - w_m_rad * gc["C"] * (P @ Q_a @ P) + B_a0 * (P @ P),
            floor=cfg["min_vel_var"],
            ceil_mat=P,
        )
        status = "n1_rad"
    else:
        A_ang, B_ang, t_A, t_B = sp
        gate = angular_gate_and_lower_bound(
            A_ang, t_A, D_box, cfg["ell"], cfg["alpha"], cfg["delta"]
        )
        mats = debiased_two_channel_matrices(B_ang, t_B)
        d_bar = float(np.mean(d_H))
        z_m = mats["y_bar"] * d_bar - mats["Q_hat"] @ m
        z_d = mats["Y"].T @ (d_H - d_bar) - mats["G_d_hat"] @ m

        socp_used = False
        if mode != "T3b_rad" and gate["passed"] and gate["x"] > 0.0:
            sol = solve_socp_eq17(
                n_pts, gate["x"], P, m, cfg["r_dop"], t_B, D_box, R_budget=budget
            )
            if sol["positive"] and sol["feasible"]:
                z_g = sol["g_m"] * z_m + sol["g_d"] * z_d
                v_hat = m + P @ z_g
                # Eq. (2) form. With finite clipping and R=0 this is a proxy only.
                P_v_post = clamp_spd_2x2(
                    P - sol["f"] * (P @ P), floor=cfg["min_vel_var"], ceil_mat=P
                )
                status = "socp_2ch"
                socp_used = True

        if not socp_used:
            if is_d1:
                return x_4d, Sigma_4d, "zero_fb"
            a_rad, B_a0 = radial_fallback_gain_eq20(
                n_pts, P, m, cfg["r_dop"], t_B, D_box, R_budget=budget
            )
            z_g = a_rad * z_m
            v_hat = m + P @ z_g
            gc = geometry_constants(n_pts, D_box)
            p_max = float(np.linalg.eigvalsh(P)[-1])
            K_11 = p_max + cfg["r_dop"] / n_pts
            w_m_rad = max(0.0, 2.0 * a_rad - K_11 * a_rad * a_rad)
            # Mean LOS direction strictly from independent Branch A
            U_A = unit_vectors(A_ang)
            u_bar_A = np.mean(U_A, axis=0)
            u_norm = float(np.linalg.norm(u_bar_A))
            u_hat_A = u_bar_A / max(u_norm, 1e-6)
            Q_a = np.outer(u_hat_A, u_hat_A)
            P_v_post = clamp_spd_2x2(
                P - w_m_rad * gc["C"] * (P @ Q_a @ P) + B_a0 * (P @ P),
                floor=cfg["min_vel_var"],
                ceil_mat=P,
            )
            status = "rad_fb"

    if audit_pi is not None and status != "socp_2ch":
        P_v_post = P + B_a0 * (P @ P)
    x_new = x_4d.copy()
    if mode == "T2_semi":
        x_new[2:4] = v_hat
        return x_new, Sigma_4d, status
    elif mode == "T3a_schur" or mode == "T3c_d1cl":
        x_new[2:4] = v_hat
        return x_new, schur_4x4_cov_update(Sigma_4d, P_v_post), status
    elif mode in ("T3b_full", "T3b_rad"):
        x_new[:2] = x_4d[:2] + P_pv @ z_g
        x_new[2:4] = v_hat
        return x_new, schur_4x4_cov_update(Sigma_4d, P_v_post), status
    elif mode == "T1_frozen":
        x_new[2:4] = v_hat
        return x_new, Sigma_4d, status
    raise ValueError(mode)
