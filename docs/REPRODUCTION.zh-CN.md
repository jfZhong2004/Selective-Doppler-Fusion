# 复现指南（Reproduction Guide）

[English Version](REPRODUCTION.md) · [中文总览](../README.zh-CN.md) · [项目说明 (ZH)](Project_Document_ZH.pdf)

本文档记录已验证的软件环境、固定提交版本的外部依赖仓库、外部数据集目录布局，以及复现单元测试、受控单步诊断、View-of-Delft（VoD）定量实验和 SJTU 多传感器融合演示的完整命令。

**打包发布环境已实测通过**：13/13 单元测试、VoD 12 帧 × 3 档冒烟、SJTU 3 帧冒烟、R3 120 万次正预算模拟与 R1 条件门控诊断。

---

## 1. 已验证环境与依赖版本

- **操作系统**：Windows x64（PowerShell 5.1）。Linux 环境尚未做端到端验证。
- **Python 版本**：3.12（实测环境为 Python 3.12.4，纯 CPU 运行）。
- **LaTeX（可选，用于重新编译论文或说明文档）**：XeLaTeX（实测为 TeX Live 2025）。
- **直接依赖（`requirements.txt`）**：
  - `numpy==1.26.4`、`scipy==1.13.1`、`pandas==2.2.2`、`PyYAML==6.0.1`
  - `opencv-python==4.11.0.86`、`scikit-learn==1.4.2`、`matplotlib==3.8.4`
  - `pytest==7.4.4`、`pyquaternion==0.9.9`、`lap==0.5.14`、`shapely==2.2.0`、`tqdm==4.66.4`、`numba==0.59.1`
- **完整 Windows 锁定依赖**：`requirements-lock-windows.txt`（共 30 个固定版本包）。

在仓库根目录创建独立虚拟环境并安装依赖：

```powershell
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements-lock-windows.txt
```

---

## 2. 外部依赖仓库（固定提交版本）

完整 `pytest`（`tests/test_pipeline.py` 导入 `MCTrack`）、VoD 推理与 TrackEval 评分依赖以下两个未修改的上游仓库，脚本会将其克隆至本地 `outputs/external/`（发布包不含外部仓库代码；运行 `pytest` 无需下载原始数据集）：

| 仓库名 | 上游地址 | 固定 Commit | 许可说明 |
| :--- | :--- | :--- | :--- |
| `MCTrack` | `https://github.com/megvii-research/MCTrack.git` | `a648ee2763ea351a77ddb5232ca00d848d0e46c9` | 快照中未发现 `LICENSE` 文件，使用前请核对上游条款 |
| `4D_Radar_MOT` | `https://github.com/dinggh0817/4D_Radar_MOT.git` | `4eaca1b9cc043055a5de3b81dfddc0b22948ee23` | 上游 `LICENSE` 标注为 MIT |

阅读上游许可后，执行以下脚本拉取并校验固定提交：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_external.ps1
```

其中 `4D_Radar_MOT` 提供全部八种方法共享的公开 SMURF 三维检测框与中心距离 TrackEval 评测工具。

---

## 3. 无需外部数据集的验证项

### 3.1 完整单元测试与理论一致性测试（13 项）

先执行 `scripts/setup_external.ps1`，再运行：

```powershell
& $py -m pytest -q
```

运行 `tests/` 中的全部 13 项测试（`test_fusion.py`、`test_multimodal.py`、`test_pipeline.py`、`test_theory_audit.py`），核验高斯拆分独立性、三角去偏、SOCP 增益可行性、Schur 协方差更新、MCTrack 管线集成以及 SJTU 聚类/投影接口。

### 3.2 受控单步、门控与求解器数值诊断（R1–R3）

运行前建议固定单线程 BLAS 环境变量。所有诊断输出写入 `outputs/reproduction/roundN/<脚本名>`（R1 全量分析目录为 `outputs/reproduction/round1/analysis`），**不会覆盖** `results/roundN` 中的归档指标。

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

- **R3 — 有界外部污染正预算（`R > 0`）单步诊断**（12 组共 120 万次抽样，对应论文表 8）：
  ```powershell
  & $py -B experiments/round3/positive_budget_check.py
  ```
- **R2 — 干净截尾正预算（`R > 0`）单步诊断**（9 组共 90 万次抽样，对应论文表 7）：
  ```powershell
  & $py -B experiments/round2/positive_budget_check.py
  ```
- **R2 — 独立 SciPy SLSQP 数值交叉检验**（54 组用例、216 次初始化）：
  ```powershell
  & $py -B experiments/round2/joint_solver_check.py
  ```
- **R1 — 条件几何门控数值诊断与精确对照**（$0^\circ, 2^\circ, 5^\circ, 10^\circ$ 四档共 1,600 次抽样，对应论文表 9）：
  ```powershell
  & $py -B experiments/round1/gate_conditional_diagnostic.py
  & $py -B experiments/round1/gate_exact_comparison.py
  ```

---

## 4. 外部数据集目录布局

所有原始数据必须保存在仓库目录之外，并通过环境变量指定路径。

### 4.1 View-of-Delft（`VOD_DATA_ROOT`）

按官方[研究使用许可](https://intelligent-vehicles.org/datasets/view-of-delft/view-of-delft-dataset-research-use-license/)获取数据后，目录结构应为：

```text
$VOD_DATA_ROOT/
├── view_of_delft_PUBLIC/
│   ├── radar/training/{velodyne,calib,pose,label_2,...}
│   ├── lidar/training/...
│   └── ...
└── label_2_with_track_ids/
    └── label_2/
```

### 4.2 SJTU 实采多传感器数据（`SJTU_DATA_ROOT`）

通过课程授权渠道获取数据后，目录结构应为：

```text
$SJTU_DATA_ROOT/
├── calibration.json
├── 20241205160828_GNSS.txt
├── 20241205_radar_pcd/
├── 20241205_lidar_pcd/20241205/lidar0..2/
└── 20241205_original_image/
    ├── 120fl/          # 支持递归查找下层图像文件
    └── 120fr/          # 支持递归查找下层图像文件
```

在当前 PowerShell 会话中设置环境变量：

```powershell
$env:VOD_DATA_ROOT  = "D:\path\to\vod_data"
$env:SJTU_DATA_ROOT = "D:\path\to\sjtu_raw_data"
```

---

## 5. 复现 VoD 定量基准实验

以下命令均要求指定尚不存在的输出目录（已有目录会触发保护并报错退出）。

### 5.1 短序列冒烟验证（12 帧 × 3 档工况）

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_vod.ps1 `
    -OutputRoot outputs/reproduction/vod_smoke -SmokeFrames 12 -PythonExecutable $py
```

冒烟结果会在清单中显式标记为 `smoke`，正式汇总脚本会拒绝将其用于评分。

### 5.2 全量 VoD 验证集评估（8 种方法 × 3 档污染，共 1,296 帧）

```powershell
# 1. 运行全部 24 组全量验证（干净、1%、5% 离群污染；种子 20261225）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_vod.ps1 `
    -OutputRoot outputs/reproduction/vod_full -PythonExecutable $py

# 2. 汇总速度 RMSE、共同样本 NLL 与 TrackEval 指标
& $py -m scripts.summarize_results `
    --input outputs/reproduction/vod_full `
    --output outputs/reproduction/summary

# 3. 本地生成对比视频与图表（视频仅供本地审阅，请勿公开发布原始媒体）
& $py -m scripts.make_assets `
    --vod-output outputs/reproduction/vod_full/clean `
    --summary outputs/reproduction/summary/vod_summary.csv `
    --output outputs/reproduction/assets `
    --figure-output outputs/reproduction/figures
```

可将生成的 `outputs/reproduction/summary/vod_summary.csv` 与仓库中归档的 `results/vod_summary.csv` 核对（单步耗时随硬件浮动，不要求逐位相同）。

### 5.3 R1–R3 全量分析、追加种子复现与成对比较表

以下脚本的输出均写入 `outputs/reproduction/roundN/<脚本名>`（R1 分析目录为 `outputs/reproduction/round1/analysis`），不会覆盖 `results/roundN`：

- **R1 — 全量归档复算、NLL 分解与 255 组整序列聚类自助法区间**（须先将 `FUSION_REANALYSIS_ROOT` 指向全量 VoD 输出目录）：
  ```powershell
  $env:FUSION_REANALYSIS_ROOT = "outputs/reproduction/vod_full"
  & $py -B experiments/round1/analyze_r1.py
  & $py -B experiments/round1/summarize_r1.py
  ```
- **R2 — 5% 污染追加随机种子复现**（种子 `20261226`、`20261227`，运行 `T3b_full`、`T3b_rad`、`C2_cl`）：
  ```powershell
  & $py -B experiments/round2/run_replicates.py
  ```
- **R3 — 生成八方法 24 组成对比较表（`advantages.csv`）**：
  ```powershell
  & $py -B experiments/round3/finalize.py
  ```

---

## 6. 复现 SJTU 四模态融合与本地课堂演示视频

SJTU 管线采用离线最近时间匹配（LiDAR 60 ms / 相机 40 ms / 雷达间 25 ms 容差；实际匹配的 LiDAR/相机帧最大时间偏差 37.62 ms），并在 247/339 个 GNSS 有效帧上仅做纵向平移与多普勒自车补偿（不含转弯角速度与杆臂补偿，冷启动缺失期间采用零平移近似）。

### 6.1 短序列冒烟验证（3 帧）

```powershell
& $py -m src.sjtu_fusion --output outputs/reproduction/sjtu_smoke --limit 3
```

### 6.2 全量 339 帧运行（`L`、`LR`、`LRC` 消融与本地视频）

```powershell
& $py -m src.sjtu_fusion --output outputs/reproduction/sjtu_full
```

该命令生成 `sjtu_summary.json`、`sjtu_sync.json` 及本地课堂演示对比视频 `fusion_local.mp4`。可将统计结果与 `results/sjtu_summary.json`、`results/sjtu_sync.json` 核对。生成的视频未获公开传播授权，请仅作本地审阅。

---

## 7. 发布前合规检查

打包或公开前可运行启发式审计脚本，检查跟踪或未忽略文件中是否存在意外的二进制文件、原始数据或敏感字段：

```powershell
if (!(Test-Path .git)) { git init }
& $py -m scripts.release_audit
```

*注：`scripts/release_audit.py` 仅为启发式检查，不能替代人工核查数据授权与隐私合规。*

## 8. 编译随附论文

使用 TeX Live 2025，在仓库根目录运行（会重新生成各语言目录下的 PDF；如需保留随包定稿，可先复制目录）：

```powershell
Push-Location paper/en
latexmk -pdf -interaction=nonstopmode -halt-on-error Selective_Doppler_Fusion_EN.tex
Pop-Location
Push-Location paper/zh
latexmk -xelatex -interaction=nonstopmode -halt-on-error Selective_Doppler_Fusion_ZH.tex
Pop-Location
```
