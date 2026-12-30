# Selective Two-Channel Doppler Velocity Fusion

[中文说明](README.zh-CN.md) · [Project Document (EN)](docs/Project_Document_EN.pdf) · [项目说明 (ZH)](docs/Project_Document_ZH.pdf) · [Paper (EN)](paper/en/Selective_Doppler_Fusion_EN.pdf) · [论文 (ZH)](paper/zh/Selective_Doppler_Fusion_ZH.pdf) · [Slides (EN)](slides/Selective_Doppler_Fusion_Slides_EN.pdf) · [Reproduction Guide](docs/REPRODUCTION.md)

A lightweight, CPU-only mathematical velocity-fusion module for single-scan 4D millimeter-wave radar, integrated into the unmodified MCTrack 3D multi-object tracker. Quantitative evaluation is conducted on the public View-of-Delft (VoD) validation split using precomputed SMURF 3D detections, and four-modality heterogeneous integration is verified qualitatively on an SJTU real-vehicle recording (8 surround 4D radars, 3 LiDARs, 2 front fisheye cameras, and intermittent GNSS).

---

## Core Idea and Scope

Single-scan 4D radar measures reflector azimuths $\phi$ and radial Doppler speeds $d$, but standard linear velocity updates degrade under narrow angular spread, post-selection bias when noisy angles are reused for gating and inversion, and severe multipath or micro-Doppler outliers. Our module addresses these three bottlenecks in a single-step update:

1. **Conjugate Gaussian Fission:** Splits noisy azimuths into an independent screening branch $A$ and update branch $B$ ($A \perp B$) so angular-spread gating and clipping-interval selection do not distort the update distribution.
2. **Post-Selection Geometric Lower Bound:** Tests standardized angular spread $T$ on branch $A$ against a calibrated noncentral $\chi^2$ gate ($\alpha = 0.05$) and inverts the truncated CDF for a selective lower bound $L$ on $\lambda_{\min}(U^T U)$ with $1 - \delta = 90\%$ coverage.
3. **Two-Channel Debiased Innovations & Conic Gain Design:** Combines trigonometrically debiased mean (radial) and centered-difference (lateral) channels with prior-centered interval clipping. Maximizing the weakest-direction Loewner risk floor reduces to a convex second-order cone program (SOCP) with a unique optimal gain pair $(g_m^*, g_d^*)$ and unified zero-update or closed-form radial fallbacks.

**Scope boundaries:**
- **Single-step theory vs. multi-frame tracking:** The matrix risk transfer bound, SOCP optimality, and post-selection probability guarantees (Theorems 1–3 in the paper) hold for a single scan under explicit modeling assumptions. Propagating a floor-clamped Schur-complement proxy covariance across frames in closed-loop tracking is an engineering approximation, not a multi-step closed-loop certificate.
- **Online `R = 0` vs. positive budget `R > 0`:** Online VoD and SJTU tracking runs prior-centered clipping with `R = 0` and closed-form radial fallback for practical responsiveness. Valid positive clipping budgets (`R > 0`) are evaluated separately in controlled single-step clean-clipping (9 cells, 900,000 draws) and bounded external-corruption (12 cells, 1,200,000 draws) diagnostics.

---

## Quantitative Results on View-of-Delft (VoD)

All eight methods share identical public SMURF 3D detections (Car class), unmodified MCTrack association, and single-scan 4D radar point clouds across all four continuous VoD validation sequences (`00`, `08`, `12`, `18`; 1,296 frames). Ground-truth track IDs are never passed to any tracker.

### Eight-Method Common-Cohort Comparison (Seed `20261225`)

| Method | Code | Clean RMSE (m/s) | Clean NLL | 1% RMSE (m/s) | 1% NLL | 5% RMSE (m/s) | 5% NLL | Clean 95% Cov. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Host (MCTrack) | `A_open` | 0.887 | 2.324817 | 0.884 | 2.322929 | 0.891 | 2.326989 | 99.18% |
| Gaussian KF | `B_cl` | 3.465 | 12.675615 | 9.662 | 33.736197 | 15.106 | 134.315255 | 74.73% |
| Clip-KF | `C1_cl` | 0.812 | 3.086300 | 1.308 | 3.223170 | 1.724 | 3.399384 | 80.33% |
| Huber IRLS | `C2_cl` | **0.723** | 2.507746 | **0.758** | 2.517015 | **0.812** | 2.598419 | 81.77% |
| Frozen | `T1_frozen` | 0.762 | 2.285233 | 0.773 | 2.289381 | 0.815 | 2.314986 | 99.38% |
| Vel. feedback | `T2_semi` | 0.773 | 2.284399 | 0.783 | 2.289365 | 0.839 | 2.320485 | 99.38% |
| Radial | `T3b_rad` | 0.774 | 2.284109 | 0.783 | 2.288276 | 0.827 | 2.312804 | 99.38% |
| **Full (Ours)** | `T3b_full` | 0.773 | **2.263742** | 0.784 | **2.268902** | 0.834 | **2.299458** | 99.38% |

*Common cohorts: $N = 1{,}947$ (Clean), $N = 1{,}934$ (1% $\pm 30$ m/s impulses), $N = 1{,}866$ (5%). NLL is pooled bivariate Gaussian negative log-likelihood in nats/sample.*

- **Gain over host:** `T3b_full` cuts host MCTrack velocity RMSE by **12.89%** (clean), **11.38%** (1%), and **6.30%** (5%) on common cohorts, lifts center-distance HOTA from 54.097% to 54.239%, and lowers ID switches from 11 to 10 (mean Doppler-stage CPU runtime: **1.68 ms/target**).
- **RMSE vs. NLL & stability trade-off:** `T3b_full` achieves the lowest pooled bivariate Gaussian NLL across all eight tested modes in every regime, with conservative 99.38% empirical 95% coverage (large proxy ellipses, 48.85 (m/s)²), whereas Huber IRLS achieves lower point RMSE on the original seed but under-covers at 81.77% (7.57 (m/s)²). Across three 5% contamination seeds (`20261225`–`20261227`, separate three-method cohort $N = 1{,}952$), `T3b_full` stays in **0.832–0.838 m/s** with lowest NLL per seed, `T3b_rad` is slightly lower in RMSE (**0.821–0.830 m/s**), and Huber IRLS varies from **0.810 to 1.301 m/s** (max error up to 30.21 m/s).

---

## Qualitative Multi-Sensor Integration on SJTU Campus Data

On a 339-frame (67.8 s, 5 Hz) real-vehicle recording combining **8 surround 4D radars, 3 LiDARs, 2 front fisheye cameras, and intermittent GNSS** via offline nearest-timestamp matching (max offset **37.62 ms** across actually matched LiDAR/camera frames; GNSS valid on **247/339** frames for longitudinal-only translation and Doppler compensation, without yaw-rate or lever-arm terms):

| Mode | Active Modalities | Radar Velocity Updates | Camera Assignment Changes | Track Births |
| :--- | :--- | ---: | ---: | ---: |
| `L` | 3 LiDARs | 0 | 0 | 1,640 |
| `LR` | 3 LiDARs + 8 4D Radars | 6,582 | 0 | 1,634 |
| `LRC` | 3 LiDARs + 8 4D Radars + 2 Cameras | 6,580 | 52 | 1,637 |

This recording has **no 3D ground-truth annotations**; it serves as a qualitative verification of heterogeneous multi-sensor integration, camera HSV appearance association, and surround multi-radar velocity updating on CPU. In the release deck (`slides/Selective_Doppler_Fusion_Slides_EN.pdf`), Slide 15 replaces the real-vehicle camera screenshot and local video link with a schematic diagram (the remaining scientific content is unchanged); the classroom demo video can be reproduced locally from authorized data.

---

## Repository Layout

```text
.
├── README.md                                     # Project overview (English)
├── README.zh-CN.md                               # Project overview (Chinese)
├── docs/
│   ├── Project_Document_EN.pdf / .md             # Concise 2-page course project document (EN)
│   ├── Project_Document_ZH.pdf / .md             # Concise 2-page course project document (ZH)
│   ├── REPRODUCTION.md                           # Step-by-step reproduction guide (EN)
│   └── REPRODUCTION.zh-CN.md                     # Step-by-step reproduction guide (ZH)
├── paper/
│   ├── en/Selective_Doppler_Fusion_EN.pdf        # Full technical manuscript + LaTeX source (EN)
│   └── zh/Selective_Doppler_Fusion_ZH.pdf        # Full technical manuscript + LaTeX source (ZH)
├── slides/
│   └── Selective_Doppler_Fusion_Slides_EN.pdf    # Release deck (17 main slides / 21 overlay pages; Slide 15 schematic)
├── src/                                          # Core fusion, dataset loaders, tracking, and SJTU pipeline
├── configs/                                      # Frozen YAML configurations (vod.yaml, sjtu.yaml)
├── scripts/                                      # Evaluation, asset generation, external setup, and audit scripts
├── tests/                                        # Unit and theory-audit tests (13 pytest cases)
├── results/                                      # Archived machine-readable aggregate metrics (CSV/JSON)
├── experiments/
│   ├── round1/                                   # R1 archive verification, bootstrap, and gate diagnostics
│   ├── round2/                                   # R2 clean-clipping R>0, 3-seed replicates, and SLSQP check
│   └── round3/                                   # R3 bounded external-corruption R>0 and pairwise aggregation
├── requirements.txt                              # Direct Python dependencies
└── requirements-lock-windows.txt                 # Exact tested Windows x64 Python 3.12 dependency lock
```

---

## Quick Start

Full setup instructions, dataset directory layouts, pinned external commits, and diagnostic commands are documented in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

```powershell
# 1. Create virtual environment and install tested dependencies (Windows x64, Python 3.12)
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements-lock-windows.txt

# 2. Clone pinned external repos (required for full pytest because tests/test_pipeline.py imports MCTrack; no raw data needed)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_external.ps1

# 3. Run all 13 unit and theory-audit tests
& $py -m pytest -q

# 4. Run R3 bounded external-corruption diagnostic (1.2M draws, no external data required)
$env:PYTHONDONTWRITEBYTECODE = "1"; $env:OPENBLAS_NUM_THREADS = "1"
& $py -B experiments/round3/positive_budget_check.py
```

Package-level smoke verification passed 13/13 unit tests, VoD 12-frame × 3-condition smoke, SJTU 3-frame smoke, the R3 1.2M-draw positive-budget simulation, and the R1 gate diagnostic. For full VoD and SJTU runs, set `VOD_DATA_ROOT` / `SJTU_DATA_ROOT` as described in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

---

## Data, Privacy, and Licensing

- **No raw data or media bundled:** External datasets (VoD, SJTU), external repositories (`MCTrack`, `4D_Radar_MOT`), precomputed third-party detections, and raw/captured videos or camera frames are excluded from this package. Classroom demo videos can be reproduced locally only from authorized datasets.
- **External licenses:** VoD data is governed by its [research use license](https://intelligent-vehicles.org/datasets/view-of-delft/view-of-delft-dataset-research-use-license/). `4D_Radar_MOT` specifies MIT upstream. No `LICENSE` file was found in the pinned `MCTrack` snapshot; review upstream terms before redistribution. SJTU campus recordings have unresolved public distribution rights.
- **Original work license:** **To be determined (TBD).** The author has not yet selected an open-source license for the original code, paper, slides, and documentation in this repository. All rights remain reserved until the author publishes an explicit license.
