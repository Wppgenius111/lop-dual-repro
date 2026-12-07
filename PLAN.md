---
type: experiment-plan
project: 06_可持续性学习_LoP双类型复现（PC 上叫 lop-dual-repro）
paper: Wang, Dai, Zhang, Ma, Huang, Yu. The Dual Nature of Plasticity Loss in Deep Continual Learning: Dissection and Mitigation. NeurIPS 2025
created: 2026-11-26
updated_from: _归档/PLAN_yulab_2026-11-21.md
machine: winpc（RTX 5070 Ti 16 GB，WSL Ubuntu-24.04，项目路径 /mnt/d/experiments/lop-dual-repro）
executor: Claude Code（只负责迁移、运行、导出数据和图；分析与学习笔记由聊天中的 AI 写）
tags: [持续学习, 可塑性丧失, FTLE, 神经坍缩, Mixup, 复现, 5070Ti]
---

# 复现计划（5070 Ti 适配版）：可塑性丧失的两种类型（FTLE × 神经坍缩）与 G-Mixup

## 0. 给 Claude Code 的总说明

**先读：** `~/.claude/EXPERIMENT_SOP.md`（红线、路径、导出格式、夜间模式都按它执行）。本计划与 SOP 冲突时以本计划为准，**SOP 第 0 节红线除外**。把本文件放到项目根目录 `/mnt/d/experiments/lop-dual-repro/PLAN.md`。

### 0.1 已有进度继承（重要：先从 yulab 同步，不要重头写）

`yulab`（`ssh jinping`）的 `/opt/jinpingwei/data/experiments/lop-dual-repro/`（最新 commit `2d5f1e8`）已经完成了以下工作，**全部保留并迁移到 winpc**：
1. **共用代码与工具已完成**：`lop/core.py`、`lop/toy_run.py`、`stage0_tools/*`、`docs/deviations.md`（D1–D14）、`docs/calibration_rule.md`。
2. **阶段 0 已跑完并导出**：`vault_export/阶段0/`（含数据清单与 3 张图）。
3. **阶段 1（Type-1 toy，10 个 run）已跑完**：`runs/s1_nointv_seed0..4`（1000/1000 tasks）和 `runs/s1_reinit_seed0..4`（100/100 tasks）均已成功结束，**尚未画图与导出数据清单**。初步结果显示：末段准确率维持 0.975–0.990（未跌至 0.5），但训练前 FTLE-A 已明显左移至 −1.05 ~ −3.41（对比 Reinit 的 +0.59 ~ +1.09）。
4. **阶段 2（Type-2 toy）卡在任务 1 校准（D14）**：原校准网格（SGD 无动量、lr 0.01、100 epoch）16 个候选均未达到全部 seed ≥ 0.95（最接近为 `g=1.3, n=20000`，最差 seed 测试 0.939），尚未启动正式运行。

**开跑前第 0 步（迁移与收尾）：**
- 把 `yulab:/opt/jinpingwei/data/experiments/lop-dual-repro/` 完整同步到 `/mnt/d/experiments/lop-dual-repro/`（含 `.git`、`runs/`、`vault_export/`），不要丢弃已有数据。
- 把 `vault_export/阶段0/` 复制到 Obsidian 的 `04_Projects/实验/06_可持续性学习_LoP双类型复现/阶段0/`。
- **直接对已跑完的阶段 1 做分析、画图并导出 `阶段1/` 数据清单**（按原通过标准如实判为“未通过”，不修改历史数据）。

### 0.2 目标与额外检验

**目标（以趋势是否一致为准，不要求逐个数字对齐）：**
1. 持续学习中的可塑性丧失（LoP）分两种：**Type-1** 为类内表征坍缩，FTLE → 很负，训练与测试准确率一起掉；**Type-2** 为边界附近混沌，FTLE → 很正，训练准确率保持而测试准确率掉。
2. 出现哪一种取决于表征维度：窄网络偏 Type-1，宽网络偏 Type-2。
3. G-Mixup（类间标准 Mixup，类内“中点置信度更高”的标签）能同时防住两种 LoP，并把 FTLE 稳定在中等范围。

**额外检验（论文没做，但能检验结论是否站得住）：**
- 把 FTLE 按“类内样本”和“边界附近样本”分开统计，直接检验“Type-1 负在类内、Type-2 正在边界”。
- 同时记录饱和比例 / 死单元比例、表征有效秩、权重范数，看 FTLE 是否提供了这些已知指标之外的信息。
- 加一组“每任务重新初始化 + G-Mixup（Reinit + G-Mixup）”，区分 G-Mixup 的收益来自“保住可塑性”还是“Mixup 本身的正则化”。

**官方代码与复用：** 论文写明代码 *on request*，无公开仓库。CBP 与 Continual ImageNet 数据脚本直接复用 winpc 上项目 05（`/mnt/d/experiments/cl-replay-toy/`）已有的 `loss-of-plasticity` 仓库（Dohare et al. 2024）。

### 0.3 机器、环境与 5070 Ti 单卡并行规则

| 项 | winpc（RTX 5070 Ti 16 GB，WSL Ubuntu-24.04）设置 |
|---|---|
| 项目路径 | `/mnt/d/experiments/lop-dual-repro/` |
| Python 环境 | **直接复用** `/mnt/d/envs/` 下项目 05 阶段 4 已验证的 PyTorch 环境（`torch 2.11.0+cu130`）；若缺 `scipy`/`pandas`/`matplotlib` 再按需补充并更新 `requirements.lock` |
| 缓存与数据 | `UV_CACHE_DIR=/mnt/d/uv_cache`，`HF_HOME=/mnt/d/hf_cache`，数据集放 `/mnt/d/datasets/` |
| 导出路径 | 若 WSL 可直接写 iCloud Obsidian 目录，直接写入 `04_Projects/实验/06_可持续性学习_LoP双类型复现/阶段N/`；否则写入项目内 `vault_export/阶段N/` |

**5070 Ti 单卡优化与并发规则：**
1. 本项目所有模型都很小（toy MLP < 100 MB，Continual ImageNet CNN < 500 MB，ResNet-18 < 1.5 GB），16 GB 显存非常充裕；**瓶颈在 CPU/Python 调度与小核启动开销**。
2. **数据常驻 GPU 显存**：
   - 阶段 1–4（toy）：每个任务的训练/测试张量直接生成在 GPU 上，用切片/随机排列取 batch，**不用 CPU DataLoader**。
   - 阶段 5（Continual ImageNet）：每个任务仅 1,200 张 32×32 RGB 图像（约 3.5 MB），**每个任务开始时整批搬到 GPU 显存**，在显存内做 shuffle 和 batch 切片。
3. **单卡多进程并行**：
   - 先在 5070 Ti 上用 1–2 分钟跑一次并发吞吐测速（1 / 2 / 4 / 6 / 8 进程），选总吞吐（任务/秒）最高且显存 ≤ 80%（≤ 12.8 GB）的并发数。
   - 每个进程设置 `OMP_NUM_THREADS=2`、`MKL_NUM_THREADS=2`，防止多进程抢 CPU 线程。
   - 仅当实测确实加速时再开 `torch.compile`（先做 5 任务对照，防止编译开销反超）。
4. tmux 会话名以 `lop-` 开头，每个进程 PID 记入 `runs/<运行名>/pid`。每个 run 必须保存 `config.json`、`metrics.csv`、每隔 K 个任务的 `ftle_task{t}.npz` 以及可续跑检查点。

---

## 1. 共用定义（沿用 yulab 的 `lop/core.py`，保持口径一致）

### 1.1 FTLE（未归一化：$\lambda(x)=\log\frac{\|\delta h^{(L)}\|}{\|\delta x\|}$）
- **A（主指标）**：最大局部拉伸 $\lambda_{\max}(x)=\log\sigma_{\max}(J(x))$。toy 用 `torch.func.jacrev` + `vmap` + SVD；图像输入用 20 步幂迭代。
- **B**：10 个随机单位方向 JVP 的均值。
- **C（成对版，对应定理 3.1.2）**：近邻对 $(x_i,x_j)$ 的 $\log\frac{\|h_i-h_j\|}{\|x_i-x_j\|}$，分同类 / 异类。
- **样本分组**：按到决策边界的距离分“类内”（最远 50%）和“近边界”（最近 20%）；真实数据按输出 margin $|y_A-y_B|$ 分位数分。
- **评估时刻**：每任务训练**前**（主图口径）与训练**后**各测一次。

### 1.2 `metrics.csv` 列
`task, train_acc, test_acc, ftleA_mean, ftleA_std, ftleA_p5, ftleA_p95, ftleA_mean_within, ftleA_mean_boundary, ftleB_mean, ftleC_same_mean, ftleC_diff_mean, sat_frac, dead_frac, eff_rank, weight_norm, wall_time`

### 1.3 G-Mixup（按附录 F Algorithm 1）
- 标签平滑/预处理：主类 $1-M$，其余类均分 $M$，默认 $M=0.2$；$m\sim\mathrm{Beta}(\alpha,\alpha)$，默认 $\alpha=1.0$（D1）。
- 类间对：标准凸插值；类内对：$y^m_k=y_k+\frac{M}{2}-M|0.5-m|$，其余类均分剩余部分。
- 同时支持 MSE（toy、Continual ImageNet）和 NLL/CE（CIFAR-100）。

### 1.4 已知偏离（继承 D1–D14，新增从 D15 开始编号）
完整 D1–D14 见项目内 `docs/deviations.md`。迁移后不要重置编号。

---

## 2. 分阶段执行表（5070 Ti 路线）

| 阶段 | 内容 | 5070 Ti 预计耗时 | 状态 / 策略 |
|---|---|---|---|
| **0（迁移+补测）** | 从 yulab 同步代码与阶段 0/1 结果；在 5070 Ti 上补做并发吞吐测速；导出阶段 0 & 已跑完的阶段 1 | < 30 min | **立即可做** |
| **1b（Type-1 诊断复现）** | 针对阶段 1“FTLE 左移但准确率未掉”的现象，做预注册的小范围设置对照（详见下文），定位 Type-1 坍缩条件 | 1–2 h | 阶段 0/1 导出后由使用者确认启动 |
| **2（Type-2 toy）** | 30D 三平行超平面，12 层 × 300 宽，tanh，MSE（图 3）；先完成升级版任务 1 校准 | 1–3 h | 校准通过后启动 |
| **3（宽度扫描）** | 两个 toy 上宽度 ∈ {10, 30, 100, 300}，3 seeds（连结 Type-1 与 Type-2） | 2–5 h（夜间） | 依赖阶段 1b/2 选定设置 |
| **4（toy 上 G-Mixup + 消融）** | 7 个条件 × 3 seeds，含类内消融（附录 I、J）和 Reinit+G-Mixup | 2–5 h（夜间） | 依赖阶段 1b/2 |
| **5（CIFAR-100，原阶段 6 提前）** | Class-Incremental CIFAR-100，ResNet-18 与 0.25×（表 3、4），20 tasks × 200 epochs，3 seeds | 4–8 h（夜间） | **推荐先于 ImageNet 跑**，快速验证真实图像 G-Mixup |
| **6（Continual ImageNet，原阶段 5）** | 6a：计时 + 图 4 四种配置（1 seed）；6b：表 1/2 方法对比（先 1–3 seeds，按实测决定是否上 yulab 补满 5 seeds） | 6a: 10–24 h；6b: 视测速定 | 复用 05 的 `loss-of-plasticity` |
| **附加（可选）** | 把 FTLE 估计器跑在 05 阶段 4 的 Permuted MNIST 上，与死单元/有效秩同图对照 | ~1 h | 随时可插队 |

每个阶段完成后按 SOP 第 4、8 节导出并汇报，停下等待使用者决定（夜间模式除外）。

---

## 阶段 0（5070 Ti 迁移 + 阶段 1 既有结果导出）

**要做的：**
1. 从 `yulab` 同步 `lop-dual-repro` 到 `/mnt/d/experiments/lop-dual-repro/`。
2. 验证 winpc 现有 PyTorch 环境可正常跑通 `lop/core.py` 的冒烟测试。
3. 在 5070 Ti 上测单卡并发 1 / 2 / 4 / 6 / 8 个 toy 进程时的总吞吐（任务/秒）和显存占用，记录最优并发数。
4. 将 `vault_export/阶段0/` 导出到 Obsidian `阶段0/`。
5. **收尾阶段 1（已有 10 个 run）**：对 yulab 已跑完的 `s1_nointv_seed0..4` 和 `s1_reinit_seed0..4` 计算全部通过标准，产出 `s1_fig1`–`s1_fig5`，导出 `阶段1/数据清单_阶段1_Type1Toy_2026-11-26.md`。

**必须产出的图（阶段 1 已有数据）：**
- `s1_fig1_准确率.png`（训练/测试准确率，5 seeds 均值 ± 标准差，Reinit 虚线）
- `s1_fig2_FTLE分布.png`（第 1、250、500、1000 任务直方图叠加）
- `s1_fig3_FTLE均值_类内vs边界.png`（总体、类内、近边界三条曲线）
- `s1_fig4_其他指标.png`（饱和比例、有效秩、权重范数、FTLE 均值）
- `s1_fig5_表征坍缩示意.png`（1 个 seed 在第 1、500、1000 任务的 2D 网格 PCA）

---

## 阶段 1b：Type-1 LoP 触发条件定位（仅当阶段 1 确认未跌破 0.7 时做）

**背景：** yulab 上阶段 1（D13：Xavier normal `g=5/3`，SGD 无动量 `lr=0.01`，100 epoch）在 1000 个任务后 FTLE-A 已从 +0.8 降到 −1.05 ~ −3.41，但准确率仍在 0.975–0.990。论文图 2d 中初始 FTLE 就在约 −4，1000 任务后跌至约 −20 且准确率跌到 0.5。

**做法（预注册，写进 `docs/deviations.md` D15）：**
- 若已拿到作者回复的超参，直接按作者超参重跑阶段 1（5 seeds）。
- 若未联系作者，用 1 个 seed 先跑以下 4 组短对照（每组 500 任务，5070 Ti 上约 15–25 分钟全部跑完）：
  1. **加动量 / 增大步长**：`SGD(lr=0.05, momentum=0.9)`，其余同 D13；
  2. **Adam**：`Adam(lr=1e-3)`，其余同 D13；
  3. **默认初始化 + 更高 lr / 动量**：PyTorch 默认初始化（初始 FTLE 更负，接近论文图 2d 的 −4）+ `SGD(lr=0.05, momentum=0.9)`；
  4. **单任务更长训练**：D13 设置 + 每任务 `250 epoch`（与论文 Continual ImageNet 的 250 epoch 一致）。
- 选出“第 1 个任务测试准确率 ≥ 0.95 且 500 任务内出现明显 Type-1 下降”的一组，汇报给使用者确认后，再跑满 1000 任务 × 5 seeds。

**通过标准（与原计划一致）：**
- No Intv. 最后 100 个任务训练与测试准确率均 < 0.7，且差值 < 0.05；
- 平均 FTLE-A（训练前）与任务序号的 Spearman 相关 < −0.8；
- Reinit 准确率始终 > 0.9。

---

## 阶段 2：Type-2 LoP toy（复现论文图 3）

**任务与网络：** 输入均匀采样于 $[-1,1]^{30}$，3 个平行超平面均分 4 个区域（交替类别），每任务随机法向量并重初始化分类头；12 层 × 300 宽 tanh MLP，MSE。

**解决 D14（先做一次升级版任务 1 校准，提交规则后再跑）：**
- 沿用“只用任务 1、不看后续任务和 FTLE”的防泄露原则，将优化器候选扩展为：`SGD(lr ∈ {0.01, 0.05}, momentum=0.9)` 或 `Adam(lr=1e-3)`，`epoch ∈ {100, 200}`，`g ∈ {1.0, 1.3, 5/3}`，`n ∈ {2000, 5000, 10000}`（只跑 3 个校准 seed 100–102）。
- 选出最小 $n$ 下 3 个 seed 训练与测试均 ≥ 0.95 的设置；若仍无 ≥ 0.95 候选，汇报最接近候选由使用者拍板。

**正式运行：** No Intv. 至少 200 任务（若 200 任务时测试准确率未明显下降，延长至 1000 任务），Reinit 对照，5 seeds。

**通过标准：**
- 最后 20% 任务训练准确率 > 0.95；
- 测试准确率比前 10 个任务均值低至少 0.10；
- 平均 FTLE-A（训练前）与任务序号的 Spearman 相关 > 0.8。

**必须产出的图：** `s2_fig1`–`s2_fig4` 同阶段 1；`s2_fig5_边界混沌剖面.png`（沿穿过决策边界的直线对比第 1 个任务与最后一个任务的网络输出曲线）。

---

## 阶段 3：宽度扫描（探索性，不设通过标准）

在阶段 1b 和阶段 2 最终选定的设置上，宽度取 `{10, 30, 100, 300}`，3 seeds，产出：
- `s3_fig1_相图.png`（宽度 vs 最终训练/测试准确率，两个任务各一子图）
- `s3_fig2_FTLE分布_按宽度.png`（各宽度末期 FTLE 分布，检验左移 / 右移 / 双峰）

---

## 阶段 4：toy 上的 G-Mixup 与消融（附录 I、J）

在两个 toy 上跑 7 个条件 × 3 seeds：
1. No Intv.
2. Reinit
3. 标准 Mixup
4. G-Mixup
5. 仅类内配对的标准 Mixup（附录 J）
6. 仅类内配对的 G-Mixup（附录 J）
7. Reinit + G-Mixup（分离“保塑性”与“正则化”收益）

**通过标准：**
- G-Mixup 在两个 toy 上最后 20% 任务测试准确率均比 No Intv. 高 ≥ 0.10；
- G-Mixup 的 FTLE-A 均值全程保持在 $[-5, 5]$ 内；
- 仅类内配对时，标准 Mixup 比 G-Mixup 更早发生坍缩。

**必须产出的图：** `s4_fig1_准确率对比.png`、`s4_fig2_FTLE随任务.png`、`s4_fig3_消融.png`。

---

## 阶段 5（提前）：Class-Incremental CIFAR-100（表 3、4）

**为何提前到 Continual ImageNet 之前：** 只有 20 个增量任务，5070 Ti 单 run 约 20–40 分钟，能在一晚内跑通真实图像 + ResNet-18 + CE 下的 G-Mixup 完整对比，风险极低。

- **设置（附录 K）**：每次新增 5 类共 20 tasks，在所有已学类上评估；每任务 200 epochs，SGD（batch 100，weight decay 5e-4）；标准 ResNet-18 与 0.25× ResNet-18；所有方法均使用相同强度的 soft label（0.1）以保证公平。
- **条件（先跑 3 seeds）**：No Intv.、Retrained、L2 init、LayerNorm、CBP、G-Mixup、Retrained + G-Mixup。
- **说明**：该基准上 Retrained 与 No Intv. 差距较小，重点看 G-Mixup 相对所有基线的泛化与持续适应优势（论文 0.25× 末段 G-Mixup 0.697 vs No Intv. 0.661；标准版 0.768 vs 0.743）。
- **必须产出的图**：`s5_fig1_CIFAR100准确率曲线.png`、`s5_fig2_CIFAR100_FTLE.png`。

---

## 阶段 6：Continual ImageNet（论文图 4、表 1、表 2）

**数据与复用：** 32×32 下采样 ImageNet（1000 类，每类 600 训练 / 100 测试），数据获取与 CBP 实现参考 `/mnt/d/experiments/cl-replay-toy/` 里的 Dohare 仓库，数据存 `/mnt/d/datasets/`（单次下载超 5 GB 或需账号时先停下询问使用者）。

**网络与训练：** SmallConvNet（16-32-64 / FC 16-16）与 ConvNet（32-64-128 / FC 128-128）；每任务 250 epochs，SGD（momentum 0.9，lr 0.01，batch 100），每任务置零输出头；**每任务 1,200 张图整批常驻 GPU**。

### 6a. 计时 + 论文图 4 四种配置（1 seed）
1. 先每种网络各跑 20 tasks 实测 5070 Ti 耗时（并测试单卡并发 2 / 4 进程的总吞吐），换算 5000 tasks 和 3000 tasks 耗时。
2. 四种配置：(a) ReLU + CE + SmallConvNet，(b) Tanh + MSE + ConvNet，(c) Tanh + MSE + SmallConvNet，(d) ReLU + CE + ConvNet；每 250 任务存一次 200 张测试图的 FTLE-A（幂迭代）。
3. **5070 Ti 规模决策**：
   - 4 个配置跑满 5000 tasks 合计 ≤ 36 小时：直接跑；
   - 超过 36 小时：停下报告实测耗时，由使用者选择**缩到 3000 tasks**（论文图 4 中 No Intv. 在 2000–3000 tasks 已充分显现）或**把 6a/6b 放到 yulab 多卡跑**。

### 6b. 方法对比（表 1、表 2）
- **条件**：No Intv.、Retrained、L2 init（论文权重衰减版 + 真正的向初始权重回拉版，记入 deviations）、LayerNorm、CBP（ReLU）、G-Mixup、Retrained + G-Mixup。除 CBP 外用 ELU + MSE。
- **seed 与耗时控制**：按 6a 实测速度，5070 Ti 上默认目标 **3 seeds**（超过 48 小时先停下询问使用者，可选缩到 1 seed / 3000 tasks 或迁回 yulab 补满 5 seeds）。
- **通过标准**：排序满足 `G-Mixup ≥ CBP > L2 init`，No Intv. 末段 < 0.6；G-Mixup 最终准确率与论文值（SmallConv 0.879 / ConvNet 0.896）误差在 ±0.03 以内。
- **必须产出的图**：`s6_fig1_四种配置.png`、`s6_fig2_FTLE分布_四种配置.png`、`s6_fig3_方法对比.png`、`s6_fig4_FTLE_GMixup对比NoIntv.png`。

---

## 3. 完成标准

- [ ] `yulab` 已有代码与阶段 0/1 结果已完整同步到 winpc，未丢失任何原始数据。
- [ ] 每个阶段的数据清单、图、`metrics.csv` 齐全并导出到 Obsidian 对应 `阶段N/`。
- [ ] `docs/deviations.md` 连续记录 D1–D14 及之后所有新增偏离。
- [ ] 所有通过/不通过判定严格按事先标准如实记录，不事后改判据。
