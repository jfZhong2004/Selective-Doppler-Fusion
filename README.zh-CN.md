# 选择性双通道多普勒速度融合（Selective Two-Channel Doppler Velocity Fusion）

[English](README.md) · [项目说明 (ZH)](docs/Project_Document_ZH.pdf) · [Project Document (EN)](docs/Project_Document_EN.pdf) · [论文 (ZH)](paper/zh/Selective_Doppler_Fusion_ZH.pdf) · [Paper (EN)](paper/en/Selective_Doppler_Fusion_EN.pdf) · [演示幻灯片 (EN)](slides/Selective_Doppler_Fusion_Slides_EN.pdf) · [复现指南](docs/REPRODUCTION.zh-CN.md)

面向单扫 4D 毫米波雷达的轻量化、纯 CPU 数学速度融合模块，以未修改的 MCTrack 为三维多目标跟踪宿主。项目在公开 View-of-Delft（VoD）验证集上使用公开 SMURF 三维检测框进行定量评估，并在上海交通大学实采多传感器车载数据（8 路 4D 雷达 + 3 路 LiDAR + 2 路前向鱼眼相机 + 间歇 GNSS）上完成四模态异构融合定性验证。

---

## 核心思路与适用边界

单扫 4D 雷达可直接测量反射点方位角 $\phi$ 与径向多普勒速度 $d$，但传统线性速度更新在实车场景中面临三项耦合问题：窄张角引起的横向病态、复用含噪测角做门控与反演造成的选择后偏差，以及多径/微多普勒诱发的极端离群值。本模块在单步更新中协同处理这三类瓶颈：

1. **共轭高斯拆分（Gaussian Fission）**：将含噪方位角拆分为相互独立的检验分支 $A$ 与更新分支 $B$（$A \perp B$），确保在 $A$ 上执行角宽门控与截断定框后不畸变 $B$ 的分布。
2. **选后几何下界**：在分支 $A$ 上以非中心卡方门控（$\alpha = 0.05$）检验标准化角离散度 $T$，并通过截断分布反演给出 $\lambda_{\min}(U^T U)$ 的选后置信下界 $L$（$1 - \delta = 90\%$ 覆盖率）。
3. **双通道去偏新息与二阶锥增益设计**：结合三角矩去偏的均值（径向）与中心化差分（横向）双通道新息及先验中心区间截断，将最弱方向 Loewner 风险改善下界最大化转化为标准二阶锥规划（SOCP），得到唯一最优增益 $(g_m^*, g_d^*)$，并配置统一的零更新或闭式径向回退。

**适用范围说明**：
- **单步理论与多帧工程闭环的区别**：论文中的矩阵风险转移定理、SOCP 唯一性与选后全局概率界（定理 1–3）严格适用于显式假设下的单步观测更新；多帧闭环跟踪中采用带下界保护的 Schur 补代理协方差递推属于工程近似，不自动继承单步条件风险不等式作为多步闭环保证。
- **在线 `R = 0` 模式与正预算 `R > 0` 条件**：VoD 与 SJTU 在线跟踪采用先验中心截断配合 `R = 0` 及闭式径向回退以兼顾工程响应；有效正预算（`R > 0`）条件在受控单步实验（干净截尾 9 组共 90 万次抽样、有界外部污染 12 组共 120 万次抽样）中独立验证。

---

## View-of-Delft（VoD）定量实验结果

全部 8 种对比方法在 VoD 连续 4 段 Car 类验证序列（`00`、`08`、`12`、`18`，共 1,296 帧）上共享完全一致的公开 SMURF 三维检测框、未修改的 MCTrack 关联逻辑与单扫雷达点云，真值轨迹 ID 仅用于离线评分，不输入任何跟踪器。

### 八方法共同样本对比（种子 `20261225`）

| 方法 | 代码 | 干净 RMSE (m/s) | 干净 NLL | 1% RMSE (m/s) | 1% NLL | 5% RMSE (m/s) | 5% NLL | 干净 95% 覆盖率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 宿主（MCTrack） | `A_open` | 0.887 | 2.324817 | 0.884 | 2.322929 | 0.891 | 2.326989 | 99.18% |
| 高斯 KF | `B_cl` | 3.465 | 12.675615 | 9.662 | 33.736197 | 15.106 | 134.315255 | 74.73% |
| 截断 KF | `C1_cl` | 0.812 | 3.086300 | 1.308 | 3.223170 | 1.724 | 3.399384 | 80.33% |
| Huber IRLS | `C2_cl` | **0.723** | 2.507746 | **0.758** | 2.517015 | **0.812** | 2.598419 | 81.77% |
| 冻结先验 | `T1_frozen` | 0.762 | 2.285233 | 0.773 | 2.289381 | 0.815 | 2.314986 | 99.38% |
| 速度半闭环 | `T2_semi` | 0.773 | 2.284399 | 0.783 | 2.289365 | 0.839 | 2.320485 | 99.38% |
| 仅径向闭环 | `T3b_rad` | 0.774 | 2.284109 | 0.783 | 2.288276 | 0.827 | 2.312804 | 99.38% |
| **完整双通道（本文）** | `T3b_full` | 0.773 | **2.263742** | 0.784 | **2.268902** | 0.834 | **2.299458** | 99.38% |

*共同样本数：$N = 1{,}947$（干净）、$N = 1{,}934$（1% $\pm 30$ m/s 脉冲污染）、$N = 1{,}866$（5% 污染）。NLL 为合并二维高斯负对数似然（nats/样本）。*

- **相对宿主的提升**：在共同样本上，`T3b_full` 将 MCTrack 速度 RMSE 分别降低 **12.89%**（干净）、**11.38%**（1%）与 **6.30%**（5%）；中心距离 HOTA 由 54.097% 提升至 54.239%，ID 切换由 11 次降至 10 次；多普勒融合阶段平均 CPU 耗时 **1.68 ms/目标**。
- **RMSE 与 NLL/稳定性权衡**：`T3b_full` 在三档工况下均取得八种测试方法中最低的合并二维高斯 NLL，95% 椭圆实测覆盖率为 99.38%（偏保守，椭圆面积 48.85 (m/s)²）；Huber IRLS 在原种子上点估计 RMSE 更低，但存在欠覆盖（81.77%，面积 7.57 (m/s)²）。在 5% 污染三组随机种子（`20261225`–`20261227`，独立三方法共同样本 $N = 1{,}952$）中，`T3b_full` RMSE 稳定在 **0.832–0.838 m/s** 且每组 NLL 最低，`T3b_rad` RMSE 略低（**0.821–0.830 m/s**），而 Huber IRLS 波动至 **0.810–1.301 m/s**（最大单点误差达 30.21 m/s）。

---

## SJTU 实采多传感器定性集成验证

在 339 帧（67.8 s，5 Hz）实采车载序列上，通过离线最近时间匹配融合 **8 路环视 4D 雷达、3 路 LiDAR、2 路前向鱼眼相机与间歇 GNSS**（实际匹配的 LiDAR/相机帧最大时间偏差 **37.62 ms**；GNSS 在 **247/339** 帧有效，仅用于纵向平移与多普勒自车补偿，不含转弯角速度或杆臂补偿）：

| 模式 | 启用模态 | 雷达速度更新次数 | 相机外观改变关联次数 | 轨迹新生数 |
| :--- | :--- | ---: | ---: | ---: |
| `L` | 3 路 LiDAR | 0 | 0 | 1,640 |
| `LR` | 3 路 LiDAR + 8 路 4D 雷达 | 6,582 | 0 | 1,634 |
| `LRC` | 3 路 LiDAR + 8 路 4D 雷达 + 2 路相机 | 6,580 | 52 | 1,637 |

该实采序列**无三维真值标注**，仅用于定性验证异构传感器融合、相机 HSV 外观辅助关联及多雷达速度更新在纯 CPU 上的协同运行。发布版幻灯片（`slides/Selective_Doppler_Fusion_Slides_EN.pdf`）第 15 张主页面已用纯示意图替换实采截图与本地视频链接（其余科研内容不变）；课堂展示视频可在获取授权数据后本地复现生成。

---

## 仓库目录结构

```text
.
├── README.md                                     # 项目总览（英文）
├── README.zh-CN.md                               # 项目总览（中文）
├── docs/
│   ├── Project_Document_EN.pdf / .md             # 课程项目简明说明文档（2页，英文）
│   ├── Project_Document_ZH.pdf / .md             # 课程项目简明说明文档（2页，中文）
│   ├── REPRODUCTION.md                           # 详细复现指南（英文）
│   └── REPRODUCTION.zh-CN.md                     # 详细复现指南（中文）
├── paper/
│   ├── en/Selective_Doppler_Fusion_EN.pdf        # 完整技术论文与 LaTeX 源码（英文）
│   └── zh/Selective_Doppler_Fusion_ZH.pdf        # 完整技术论文与 LaTeX 源码（中文）
├── slides/
│   └── Selective_Doppler_Fusion_Slides_EN.pdf    # 发布版幻灯片（17张主页面/21页叠加；Slide 15 为纯示意图）
├── src/                                          # 核心融合算法、数据读取、跟踪与 SJTU 管线
├── configs/                                      # 冻结实验配置（vod.yaml, sjtu.yaml）
├── scripts/                                      # 批量评估、图表/视频生成、外部仓库拉取与发布检查
├── tests/                                        # 单元测试与理论一致性测试（13 项 pytest 用例）
├── results/                                      # 归档机器可读聚合指标（CSV/JSON）
├── experiments/
│   ├── round1/                                   # R1 归档核验、聚类自助法与门控数值诊断
│   ├── round2/                                   # R2 干净截尾 R>0、三种子复现与 SLSQP 交叉验证
│   └── round3/                                   # R3 有界外部污染 R>0 与成对指标汇总
├── requirements.txt                              # 直接 Python 依赖
└── requirements-lock-windows.txt                 # 已验证的 Windows x64 Python 3.12 完整依赖锁定
```

---

## 快速开始

完整的环境配置、外部数据目录结构、固定外部仓库版本及全量复现命令见 [docs/REPRODUCTION.zh-CN.md](docs/REPRODUCTION.zh-CN.md)。

```powershell
# 1. 创建虚拟环境并安装已验证依赖（Windows x64, Python 3.12）
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements-lock-windows.txt

# 2. 拉取固定提交版本的外部仓库（运行完整 pytest 前需执行，因 tests/test_pipeline.py 导入 MCTrack；无需原始数据）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_external.ps1

# 3. 运行全部 13 项单元测试与理论核验
& $py -m pytest -q

# 4. 运行 R3 有界外部污染单步正预算诊断（120 万次模拟，无需外部数据）
$env:PYTHONDONTWRITEBYTECODE = "1"; $env:OPENBLAS_NUM_THREADS = "1"
& $py -B experiments/round3/positive_budget_check.py
```

打包环境已实测通过 13/13 单元测试、VoD 12 帧 × 3 档冒烟、SJTU 3 帧冒烟、R3 120 万次正预算模拟与 R1 门控诊断。运行完整 VoD 与 SJTU 实验前，请按 [docs/REPRODUCTION.zh-CN.md](docs/REPRODUCTION.zh-CN.md) 配置 `VOD_DATA_ROOT` 与 `SJTU_DATA_ROOT` 环境变量。

---

## 数据、隐私与许可声明

- **不含原始数据与实采媒体**：本发布包不包含任何原始数据集（VoD、SJTU）、外部仓库代码（`MCTrack`、`4D_Radar_MOT`）、第三方预计算检测文件、私有网盘链接、密钥或实采视频/照片；课堂演示视频需在获得数据授权后本地运行脚本复现。
- **外部依赖许可**：VoD 数据受其[研究使用许可](https://intelligent-vehicles.org/datasets/view-of-delft/view-of-delft-dataset-research-use-license/)约束；`4D_Radar_MOT` 上游标注为 MIT 许可；固定版本的 `MCTrack` 快照中未发现 `LICENSE` 文件，使用或再分发前请核对上游条款；SJTU 实采数据尚未确认公开传播授权。
- **本项目原创部分许可**：**待作者确定（TBD）**。作者尚未为本仓库中的原创代码、论文、幻灯片与文档指定开源许可证；在作者明确声明许可证前保留全部权利。
