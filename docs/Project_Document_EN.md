# Course Project Document: Selective Two-Channel Doppler Velocity Fusion

**Author:** Jingfeng Zhong (solo course project) · **Date:** December 2026  
**Companion Deliverables:** [Slides (EN, 17 slides / 21 overlay pages)](../slides/Selective_Doppler_Fusion_Slides_EN.pdf) · [Full Paper (EN)](../paper/en/Selective_Doppler_Fusion_EN.pdf) · [Full Paper (ZH)](../paper/zh/Selective_Doppler_Fusion_ZH.pdf) · [Reproduction Guide](REPRODUCTION.md) · [README](../README.md)

---

## 1. Work Completed and Individual Role

This solo course project develops and evaluates a lightweight, CPU-only velocity-fusion module for single-scan 4D millimeter-wave radar inside an unmodified 3D multi-object tracker (`MCTrack`). Instead of training a heavy neural detector or altering host association heuristics, the project isolates the planar velocity-update stage, combining finite-sample conditional risk bounds with convex conic gain design, and validates the module quantitatively on View-of-Delft (VoD) and qualitatively on a four-modality SJTU real-vehicle recording.

- **Author role (Jingfeng Zhong):** Responsible for research design, organizing implementation and verification, analyzing experimental results, and preparing the presentation and final report.
- **AI-tool disclosure:** AI coding and research agents were used to assist with theoretical derivation checks, code implementation, experiment scripting, and documentation drafting; the author reviewed, verified, and made all technical decisions and final reporting choices.

---

## 2. System Architecture and Analytical Scope

As shown on **Slide 2** (PDF p. 2) and **Slide 13** (PDF p. 17), the pipeline separates multi-sensor tracking from the single-step velocity-fusion module:

- **Upper tier (heterogeneous tracking loop):** Camera imagery enters strictly via 3D-to-2D LiDAR projection (HSV histograms with Hellinger distance in Hungarian association). LiDAR clusters or public 3D detections drive constant-velocity (CV) prediction and position Kalman updates to provide a 2D velocity prior $(m, P)$ and spatial ROI. Single-scan 4D radar azimuths $\phi$ and radial Doppler speeds $d$ inside the ROI enter the velocity-update module, whose output feeds back through a coupled Schur-complement $4 \times 4$ covariance update.
- **Lower tier (selective two-channel velocity module):** Splits $\phi$ via Gaussian fission, gates angular spread, clips Doppler around prior predictions, solves a 2D conic gain problem, and falls back smoothly when geometric evidence is weak.

**Scope boundaries:** (1) Theorems 1–3 hold for a **single scan** under explicit modeling assumptions; propagating a floor-clamped Schur proxy covariance across frames in closed-loop tracking is an engineering filter approximation rather than a multi-step closed-loop guarantee. (2) Online VoD and SJTU tracking runs prior-centered clipping with `R = 0` and closed-form radial fallback for responsiveness on sparse single-radar scans, while valid positive budgets (`R > 0`) are evaluated separately in controlled single-step diagnostics.

---

## 3. Core Technical Innovations

Naive linear Doppler updates break down under three coupled mechanisms (**Slide 4**, PDF pp. 4–5): narrow-angle lateral blowup, post-selection bias when noisy angles are reused for gating and inversion, and multipath/micro-Doppler outliers. Our selective two-channel framework (**Slide 5**, PDF pp. 6–7) addresses these with three tools and three main theorems (full derivations in `paper/`):

1. **Conjugate Gaussian Fission (Slide 6, PDF p. 8):** Splits noisy azimuths into independent screening ($A$) and update ($B$) branches ($\tau = 1.5$, $A \perp B$) so angular gating and clipping-interval choices on $A$ do not distort $B$.
2. **Angular-Spread Gating & Selective Lower Bound (Slide 7, PDF p. 9):** Tests standardized spread $T$ on branch $A$ against a noncentral $\chi^2$ threshold ($\alpha = 0.05$) and inverts the truncated CDF for a selective lower bound $L$ on $\lambda_{\min}(U^T U)$ with $90\%$ coverage ($\delta = 0.10$), returning $L = 0$ in the buffer zone above threshold to block noise-induced lateral overconfidence.
3. **Prior-Centered Clipping & Conic Gains (Slides 8–12, PDF pp. 10–16):** Clips Doppler around branch-$A$ predictions under a tail/outlier budget $R$ and combines trigonometrically debiased radial ($z_m$) and lateral ($z_d$) channels:
   - **Theorem 1 (Slide 9, PDF pp. 11–12):** Correlation-free Loewner matrix risk transfer bound penalizing clipping bias automatically via uncentered second moments.
   - **Theorem 2 (Slides 10–11, PDF pp. 13–15):** Maximizing the weakest-direction certified floor reduces to a standard SOCP with a unique optimal gain pair $(g_m^*, g_d^*)$, running in **1.68 ms/target** mean CPU time on clean VoD (54-case SciPy SLSQP cross-check max discrepancy: $2.72 \times 10^{-11}$).
   - **Theorem 3 (Slide 12, PDF p. 16):** Unified fallback whenever the gate or positive-gain test fails gives $\ge 90\%$ conditional risk coverage on passed scans and $\le 0.5\%$ weak-scan violation probability under zero-update fallback (closed-form radial fallback is also analyzed in the paper).

---

## 4. Quantitative Evaluation on View-of-Delft (VoD)

All eight tested modes share identical public SMURF 3D detections (Car class), unmodified `MCTrack` association, and single-scan 4D radar clouds across all four continuous VoD validation sequences (`00`, `08`, `12`, `18`; 1,296 frames; **Slides 3 & 14**, PDF pp. 3 & 18; full 8-method table in `paper/` and `results/vod_summary.csv`). Ground-truth track IDs never enter inference.

### Core Common-Cohort Summary (Seed `20261225`)

| Method | Clean RMSE (m/s) | Clean NLL | 1% RMSE (m/s) | 1% NLL | 5% RMSE (m/s) | 5% NLL | Clean 95% Cov. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Host (`MCTrack`) | 0.887 | 2.324817 | 0.884 | 2.322929 | 0.891 | 2.326989 | 99.18% |
| Gaussian KF | 3.465 | 12.675615 | 9.662 | 33.736197 | 15.106 | 134.315255 | 74.73% |
| Huber IRLS | **0.723** | 2.507746 | **0.758** | 2.517015 | **0.812** | 2.598419 | 81.77% |
| Radial (`T3b_rad`) | 0.774 | 2.284109 | 0.783 | 2.288276 | 0.827 | 2.312804 | 99.38% |
| **Full (`T3b_full`, Ours)** | 0.773 | **2.263742** | 0.784 | **2.268902** | 0.834 | **2.299458** | 99.38% |

*8-method common cohorts: $N = 1{,}947$ (Clean), $N = 1{,}934$ (1% $\pm 30$ m/s impulses), $N = 1{,}866$ (5%).*

- **Gain over host:** `T3b_full` lowers `MCTrack` velocity RMSE by **12.89%** (clean), **11.38%** (1%), and **6.30%** (5%) on common cohorts, lifts center-distance HOTA from 54.097% to 54.239%, and reduces ID switches from 11 to 10.
- **RMSE–NLL trade-off & seed stability:** `T3b_full` achieves the lowest pooled bivariate Gaussian NLL among all eight tested modes in every regime (with conservative 99.38% empirical 95% coverage and larger proxy ellipses, 48.85 (m/s)²), while Huber IRLS achieves lower point RMSE on the original seed but under-covers at 81.77% (7.57 (m/s)²). Across three 5% random seeds (`20261225`–`20261227`, separate 3-method cohort $N = 1{,}952$), `T3b_full` stays in **0.832–0.838 m/s** with the lowest NLL per seed, `T3b_rad` is slightly lower in RMSE (**0.821–0.830 m/s**), and Huber IRLS spans **0.810–1.301 m/s** (max error up to 30.21 m/s).
- **Controlled `R > 0` & gate diagnostics:** In fixed-$A$ single-step tests with valid positive budgets, 4/9 clean-clipping cells (900,000 draws) and 4/12 bounded external-corruption cells (1,200,000 draws, $\pm 1$ m/s Bernoulli perturbations) achieve positive certified gains ($f_{\mathrm{num}} > 0$) with simultaneous radial and lateral MSE reductions; the 1,600-draw conditional gate check confirms zero classification disagreements across $0^\circ$–$10^\circ$.

---

## 5. Qualitative Multi-Sensor Verification on SJTU Campus Data

Matching **Slide 15** (PDF p. 19), the module was integrated into a four-modality pipeline on a 339-frame (67.8 s, 5 Hz) SJTU real-vehicle recording combining **8 surround 4D radars, 3 LiDARs, 2 front fisheye cameras, and intermittent GNSS**. Association uses offline nearest-timestamp matching (max offset **37.62 ms** across actually matched LiDAR/camera frames), with GNSS valid on **247/339** frames for longitudinal-only translation and Doppler compensation (no yaw-rate or lever-arm terms; zero-translation approximation during startup outage):

| Mode | Active Sensors | Radar Velocity Updates | Camera Assignment Changes | Track Births |
| :--- | :--- | ---: | ---: | ---: |
| `L` | 3 LiDARs (DBSCAN clusters) | 0 | 0 | 1,640 |
| `LR` | 3 LiDARs + 8 4D Radars | 6,582 | 0 | 1,634 |
| `LRC` | 3 LiDARs + 8 4D Radars + 2 Cameras | 6,580 | 52 | 1,637 |

Because this sequence has **no 3D ground-truth annotations**, it verifies heterogeneous multi-sensor integration, camera HSV appearance association, and surround multi-radar velocity fusion qualitatively rather than claiming SJTU accuracy gains. In the release slides, Slide 15 replaces the real-vehicle camera screenshot and local video link with a schematic diagram (the remaining scientific content is unchanged); the classroom demo video can be reproduced locally from authorized data.

---

## 6. Code Entry Points, Reproduction, and Licensing

- **Core code & configs:** `src/fusion/selective.py`, `src/fusion/update.py`, `src/infer.py`, `src/score.py`, `src/sjtu_fusion.py`, `configs/vod.yaml`, `configs/sjtu.yaml`, and archived aggregates in `results/`.
- **Reproduction:** See [REPRODUCTION.md](REPRODUCTION.md) for Windows x64 Python 3.12 setup (`requirements-lock-windows.txt`), `scripts/setup_external.ps1` (pinned `MCTrack` `a648ee27` and `4D_Radar_MOT` `4eaca1b9`, required before full `pytest`), `experiments/round1..3/` diagnostics (writing to `outputs/reproduction/roundN/` without overwriting `results/roundN`), and VoD/SJTU commands.
- **Data & licensing:** No raw datasets, external repositories, private cloud links, or captured videos are bundled. The open-source license for original code and documentation is **pending author selection (TBD)**.
