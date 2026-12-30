# Reproduction Guide

[中文复现指南](REPRODUCTION.zh-CN.md) · [README](../README.md) · [Project Document (EN)](Project_Document_EN.pdf)

This guide documents the tested software environment, pinned external repositories, external dataset layouts, and exact commands to reproduce unit tests, controlled single-step diagnostics, View-of-Delft (VoD) quantitative benchmarks, and SJTU multi-sensor integration runs.

**Verified in the packaged release environment:** 13/13 unit tests, VoD 12-frame × 3-condition smoke, SJTU 3-frame smoke, R3 1.2M-draw positive-budget simulation, and R1 conditional gate diagnostic all passed.

---

## 1. Tested Environment & Dependencies

- **Operating system:** Windows x64 (PowerShell 5.1). Linux has not been end-to-end verified.
- **Python:** 3.12 (tested on Python 3.12.4, CPU-only).
- **LaTeX (optional, for compiling papers or documents):** XeLaTeX (tested with TeX Live 2025).
- **Direct Python dependencies (`requirements.txt`):**
  - `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, `PyYAML==6.0.1`
  - `opencv-python==4.11.0.86`, `scikit-learn==1.4.2`, `matplotlib==3.8.4`
  - `pytest==7.4.4`, `pyquaternion==0.9.9`, `lap==0.5.14`, `shapely==2.2.0`, `tqdm==4.66.4`, `numba==0.59.1`
- **Full tested Windows lockfile:** `requirements-lock-windows.txt` (30 pinned packages).

Create an isolated virtual environment from the repository root:

```powershell
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements-lock-windows.txt
```

---

## 2. External Repositories (Pinned Commits)

Full `pytest` (`tests/test_pipeline.py` imports `MCTrack`), VoD inference, and TrackEval scoring rely on two unmodified upstream repositories cloned into `outputs/external/` (not bundled in this package; no raw dataset is required to run `pytest`):

| Repository | Upstream URL | Pinned Commit | License Note |
| :--- | :--- | :--- | :--- |
| `MCTrack` | `https://github.com/megvii-research/MCTrack.git` | `a648ee2763ea351a77ddb5232ca00d848d0e46c9` | No `LICENSE` file found in snapshot; verify upstream rights |
| `4D_Radar_MOT` | `https://github.com/dinggh0817/4D_Radar_MOT.git` | `4eaca1b9cc043055a5de3b81dfddc0b22948ee23` | MIT (per upstream `LICENSE`) |

Review upstream licenses first, then clone and verify the exact commits:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_external.ps1
```

`4D_Radar_MOT` supplies the precomputed SMURF 3D detections and center-distance TrackEval evaluator used across all eight VoD modes.

---

## 3. Verification Without External Datasets

### 3.1 Full Unit & Theory-Audit Suite (13 Tests)

After running `scripts/setup_external.ps1`:

```powershell
& $py -m pytest -q
```

This runs all 13 tests in `tests/` (`test_fusion.py`, `test_multimodal.py`, `test_pipeline.py`, `test_theory_audit.py`), verifying Gaussian fission orthogonality, trigonometric debiasing, SOCP gain feasibility, Schur covariance updates, MCTrack pipeline integration, and SJTU clustering/projection logic.

### 3.2 Controlled Single-Step, Gate & Solver Diagnostics (R1–R3)

Set deterministic single-thread BLAS flags before running the standalone diagnostic scripts. All diagnostic outputs write under `outputs/reproduction/roundN/<script_name>` (and `outputs/reproduction/round1/analysis` for R1 analysis) and **never overwrite** archived metrics in `results/roundN`.

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

- **R3 — Bounded external-corruption `R > 0` diagnostic** (12 cells, 1,200,000 draws; Table 8 in the paper):
  ```powershell
  & $py -B experiments/round3/positive_budget_check.py
  ```
- **R2 — Clean-clipping `R > 0` diagnostic** (9 cells, 900,000 draws; Table 7 in the paper):
  ```powershell
  & $py -B experiments/round2/positive_budget_check.py
  ```
- **R2 — Independent SciPy SLSQP numerical cross-check** (54 cases, 216 starts):
  ```powershell
  & $py -B experiments/round2/joint_solver_check.py
  ```
- **R1 — Conditional geometry-gate diagnostic & exact comparison** (1,600 draws across $0^\circ, 2^\circ, 5^\circ, 10^\circ$; Table 9 in the paper):
  ```powershell
  & $py -B experiments/round1/gate_conditional_diagnostic.py
  & $py -B experiments/round1/gate_exact_comparison.py
  ```

---

## 4. External Dataset Layouts

Raw datasets are read exclusively through environment variables and must stay outside the repository directory.

### 4.1 View-of-Delft (`VOD_DATA_ROOT`)

Obtain VoD under its [research use license](https://intelligent-vehicles.org/datasets/view-of-delft/view-of-delft-dataset-research-use-license/) and arrange `VOD_DATA_ROOT` as:

```text
$VOD_DATA_ROOT/
├── view_of_delft_PUBLIC/
│   ├── radar/training/{velodyne,calib,pose,label_2,...}
│   ├── lidar/training/...
│   └── ...
└── label_2_with_track_ids/
    └── label_2/
```

### 4.2 SJTU Real-Vehicle Multi-Sensor Data (`SJTU_DATA_ROOT`)

Obtain authorized access through the course distribution channel and arrange `SJTU_DATA_ROOT` as:

```text
$SJTU_DATA_ROOT/
├── calibration.json
├── 20241205160828_GNSS.txt
├── 20241205_radar_pcd/
├── 20241205_lidar_pcd/20241205/lidar0..2/
└── 20241205_original_image/
    ├── 120fl/          # recursive image discovery
    └── 120fr/          # recursive image discovery
```

Set both environment variables in your PowerShell session:

```powershell
$env:VOD_DATA_ROOT  = "D:\path\to\vod_data"
$env:SJTU_DATA_ROOT = "D:\path\to\sjtu_raw_data"
```

---

## 5. Reproducing VoD Quantitative Benchmarks

All commands below write to fresh, non-existent output directories (existing directories are protected and raise an error).

### 5.1 Short Smoke Check (12 Frames × 3 Conditions)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_vod.ps1 `
    -OutputRoot outputs/reproduction/vod_smoke -SmokeFrames 12 -PythonExecutable $py
```

Smoke runs are explicitly tagged `smoke` in their manifests and are rejected by the formal scoring/summary scripts.

### 5.2 Full VoD Validation Run (All 8 Modes × 3 Contamination Regimes, 1,296 Frames)

```powershell
# 1. Run all 24 full-split evaluations (clean, 1%, 5% outliers; seed 20261225)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_vod.ps1 `
    -OutputRoot outputs/reproduction/vod_full -PythonExecutable $py

# 2. Aggregate velocity, paired NLL, and TrackEval metrics
& $py -m scripts.summarize_results `
    --input outputs/reproduction/vod_full `
    --output outputs/reproduction/summary

# 3. Generate local comparison videos and figures (keep local; do not publish raw media)
& $py -m scripts.make_assets `
    --vod-output outputs/reproduction/vod_full/clean `
    --summary outputs/reproduction/summary/vod_summary.csv `
    --output outputs/reproduction/assets `
    --figure-output outputs/reproduction/figures
```

Verify that `outputs/reproduction/summary/vod_summary.csv` matches the archived aggregate table in `results/vod_summary.csv` (wall-clock timing varies by CPU).

### 5.3 R1–R3 Full Analysis, Replicates & Pairwise Comparison Tables

All outputs below write under `outputs/reproduction/roundN/<script_name>` (or `outputs/reproduction/round1/analysis` for R1) without overwriting `results/roundN`:

- **R1 — Full reanalysis, NLL decomposition, and 256-draw whole-sequence bootstrap (255 valid draws if the empty sequence is drawn four times)** (point `FUSION_REANALYSIS_ROOT` to your full VoD output first):
  ```powershell
  $env:FUSION_REANALYSIS_ROOT = "outputs/reproduction/vod_full"
  & $py -B experiments/round1/analyze_r1.py
  & $py -B experiments/round1/summarize_r1.py
  ```
- **R2 — Three-seed 5% replicates** (`20261226`, `20261227` for `T3b_full`, `T3b_rad`, `C2_cl`):
  ```powershell
  & $py -B experiments/round2/run_replicates.py
  ```
- **R3 — Pairwise eight-method comparison table (`advantages.csv`)**:
  ```powershell
  & $py -B experiments/round3/finalize.py
  ```

---

## 6. Reproducing SJTU Four-Modality Integration & Local Demo Video

The SJTU pipeline uses offline nearest-timestamp matching (60 ms LiDAR / 40 ms camera / 25 ms inter-radar tolerances; max offset 37.62 ms across actually matched LiDAR/camera frames) and longitudinal-only GNSS translation/Doppler compensation on the 247/339 GNSS-valid frames (no yaw-rate or lever-arm compensation; zero-translation approximation during startup outage).

### 6.1 Short Smoke Check (3 Frames)

```powershell
& $py -m src.sjtu_fusion --output outputs/reproduction/sjtu_smoke --limit 3
```

### 6.2 Full 339-Frame Run (`L`, `LR`, `LRC` Ablations + Local Classroom Video)

```powershell
& $py -m src.sjtu_fusion --output outputs/reproduction/sjtu_full
```

This writes `sjtu_summary.json`, `sjtu_sync.json`, and the local classroom comparison video (`fusion_local.mp4`). Compare the summary counts against `results/sjtu_summary.json` and `results/sjtu_sync.json`. Keep generated videos local unless public distribution and privacy clearance are obtained.

---

## 7. Release Hygiene Check

Before archiving or publishing any modified tree, run the heuristic audit script to check for tracked/unignored binaries, raw data, or accidental secrets:

```powershell
if (!(Test-Path .git)) { git init }
& $py -m scripts.release_audit
```

*Note: `scripts/release_audit.py` is a heuristic check and does not replace manual review of data licenses and personal privacy.*

## 8. Compile the included papers

With TeX Live 2025, run from the repository root (output PDFs will be regenerated in their respective folders; copy the folders first if you want to preserve the shipped PDFs):

```powershell
Push-Location paper/en
latexmk -pdf -interaction=nonstopmode -halt-on-error Selective_Doppler_Fusion_EN.tex
Pop-Location
Push-Location paper/zh
latexmk -xelatex -interaction=nonstopmode -halt-on-error Selective_Doppler_Fusion_ZH.tex
Pop-Location
```
