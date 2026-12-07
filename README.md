# LoP 双类型复现（`lop-dual-repro`）

对 NeurIPS 2025 论文 ***The Dual Nature of Plasticity Loss in Deep Continual Learning: Dissection and Mitigation***（Wang, Dai, Zhang, Ma, Huang, Yu, 2025）的独立 PyTorch 复现与完整实验记录。

> **仓库说明：** 本仓库仅保留**全部实验代码、偏离记录、推进日志、各阶段数据清单、汇总 CSV 与结果图**，不包含模型权重（`*.pt`）、原始中间大文件（`*.npz`）与数据集。全部实验在单张 **RTX 5070 Ti（16 GB）** 上完成（阶段 0 与阶段 1 初版在实验室 3090 启动后迁至 5070 Ti）。

---

## 一、核心复现结论总览（阶段 0–5）

| 阶段 | 主题 | 核心结果 | 数据清单 |
|---|---|---|---|
| **阶段 0** | 工具验证（FTLE × UFM） | FTLE-A 与有限差分相对误差 < 1%，复现随机深网络有序→混沌相变；5070 Ti 最优并发 8 进程（~0.6 task/s，显存 3.7 GB） | [数据清单_阶段0](results/阶段0/数据清单_阶段0_工具验证_2026-11-21.md) |
| **阶段 1 / 1b** | Type-1 LoP（2D XOR，12L×10W，1000 tasks × 5 seeds） | 末 100 任务训练 `0.545 ± 0.055`、测试 `0.540 ± 0.055`（Reinit `0.987`）；训练前 FTLE-A 从 `-4.34` 跌至 **`-29.28`**（均值曲线 Spearman `-0.949`）；**有效秩塌缩至 `1.35`**（PCA 压成 1D 线） | [阶段1 (D13)](results/阶段1/数据清单_阶段1_Type1Toy_2026-11-26.md) · [阶段1b 正式](results/阶段1/数据清单_阶段1b_Type1Toy正式_2026-11-27.md) |
| **阶段 2** | Type-2 LoP（30D 超平面，12L×300W，200 tasks × 5 seeds） | **全部通过**：训练恒为 **`1.000 ± 0.000`**，测试从 `0.963` 跌至 **`0.585 ± 0.004`**（Reinit `0.955`）；FTLE-A 单调升至 **`+4.10`**（逐 seed Spearman `+0.989`）；**有效秩反向暴涨 3.1× 至 `204.4`** | [数据清单_阶段2](results/阶段2/数据清单_阶段2_Type2Toy_2026-11-27.md) |
| **阶段 3** | 宽度扫描（`w ∈ {10, 30, 100, 300}`，论文外补充） | 在同一 30D 任务（`s2`）上仅改宽度即完整扫出相变：`w=10` 纯 Type-1（`FTLE -4.97`）→ `w=30` **临界双态分叉**（`-7.98 / +4.0`）→ `w=100/300` 强 Type-2（`+5.31 / +4.13`） | [数据清单_阶段3](results/阶段3/数据清单_阶段3_宽度扫描_2026-11-29.md) |
| **阶段 4** | Toy 上 G-Mixup 与 7 条件消融（3 seeds） | G-Mixup 全程把 FTLE-A 钉在 `[-2.80, +2.76]` 内：`s1` 从 `0.552` 救回 **`0.974`**（+42.2 pp）；`s2` 从 `0.583` 提至 **`0.668`**（+8.5 pp，受 30D 交替超平面非凸插值限制，`Reinit+G-Mixup` 为 `0.747`） | [数据清单_阶段4](results/阶段4/数据清单_阶段4_GMixup消融_2026-12-03.md) |
| **阶段 5** | Class-Incremental CIFAR-100（20 tasks，表 3/4） | `0.25× ResNet-18`（3 seeds）：`G-Mixup 0.702 ≈ Reinit 0.701 > No Intv. 0.686`（FTLE `+2.49` vs `+2.89`）；标准 `1.0× ResNet-18`（seed 0）：`G-Mixup 0.775 > No Intv. 0.750`（**+2.5 pp**） | [数据清单_阶段5 全量](results/阶段5/数据清单_阶段5_CIFAR100_全量_2026-12-03.md) |

---

## 二、关键结果图一览

### 1. Type-1（类内坍缩）vs Type-2（边界混沌）
| Type-1 LoP（阶段 1b，10 宽，5 seeds） | Type-2 LoP（阶段 2，300 宽，5 seeds） |
|---|---|
| ![s1b_acc](results/阶段1/figures/s1b_fig1_准确率.png) | ![s2_acc](results/阶段2/figures/s2_fig1_准确率.png) |
| ![s1b_ftle](results/阶段1/figures/s1b_fig2_FTLE分布.png) | ![s2_ftle](results/阶段2/figures/s2_fig2_FTLE分布.png) |

### 2. 宽度相变图（阶段 3：同一任务从 Type-1 连续过渡到 Type-2）
![s3_phase](results/阶段3/figures/s3_fig1_相图.png)

### 3. G-Mixup 的 FTLE 稳定效果（阶段 4）与 CIFAR-100 真实图像验证（阶段 5）
![s4_ftle](results/阶段4/figures/s4_fig2_FTLE随任务.png)
![s5_c100](results/阶段5/figures/s5_fig1_CIFAR100准确率曲线_全量.png)

---

## 三、仓库目录结构

```text
lop-dual-repro/
├── README.md                 # 项目总览与核心结论
├── PLAN.md                   # RTX 5070 Ti 适配版实验计划
├── PROGRESS.md               # 推进日志
├── requirements.lock         # Python 环境依赖清单
├── docs/
│   ├── calibration_rule.md   # 任务 1 防泄露校准规则
│   └── deviations.md         # 与论文/计划的全部偏离记录（D1–D18）
├── lop/
│   ├── core.py               # MLP、FTLE-A/B/C、有效秩、饱和比例、任务生成器
│   └── toy_run.py            # 可续跑的持续学习训练与评测主程序（含宽度覆盖与 G-Mixup 消融）
├── stage0_tools/             # FTLE/UFM 检验、5070 Ti 并发测速、任务 1 校准
├── stage1_type1_toy/         # 阶段 1b 诊断脚本
├── stage6_cifar100/          # 阶段 5 CIFAR-100（GPU 常驻增强 + 幂迭代 FTLE + G-Mixup）
├── queue/                    # 夜间队列调度脚本与自动生成的夜间报告
├── scripts/                  # 汇总分析与画图导出脚本
└── results/                  # 阶段 0–5 完整数据清单、汇总 CSV 与结果图
```

---

## 四、复现与实验严谨性记录

- **防泄露校准**：论文未公布 toy 的学习率、动量与初始化，本项目在运行前固定并提交了 [docs/calibration_rule.md](docs/calibration_rule.md)，仅使用任务 1（校准 seed 100–102，与正式 seed 0–4 严格隔离）选定基础设置。
- **如实记录未通过项**：包括阶段 1 无动量版未跌破 0.70、阶段 3 `s1 w=300` 在大步长下任务 1 梯度爆炸（D18）、阶段 4 `s2` 因非凸区域插值未达 +0.10 判据等，全部完整记录于 [docs/deviations.md](docs/deviations.md) 与各阶段数据清单，未事后修改判据。
