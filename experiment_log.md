# 实验日志（Experiment Log）

> 只追加，不改写历史。每条记录：日期 / 阶段 / 目标 / 改动 / 命令 / 结果 / 结论或下一步 / commit。

## 2026-12-18 · Phase 0 · 只读检查

- **目标**：检查工作区仓库、设备、数据集、PDF 工具链；给出 baseline + ablation 矩阵与耗时估计；不写训练代码。
- **环境**：Python 3.9.25（`D:/conda_envs/pytorch/python.exe`），torch 2.8.0+cu128，torchvision 0.23.0+cu128；CUDA 可用；RTX 3060 Laptop 6GB；Ryzen 7 5800H（8C/16T）；RAM 15.4GB；D 盘可用约 180GB。
- **数据**：复用已有 MNIST raw（`ddpm_handbook/data/MNIST/raw`，64MB）。
- **PDF 工具链**：xelatex/lualatex/tectonic/typst/quarto/weasyprint 均缺失；可用 pandoc 3.8、Node 22.23.4、Edge、Paged.js 既有管线、`.buildtools/pylibs` 中的 PyMuPDF。采用 HTML+CSS+Paged.js+Edge 打印路线。
- **GitHub**：连接器身份 `taiyi021`（只读）。尝试 `create_repository("ddpm-learning-lab")` 返回 `403 Resource not accessible by integration`。本地 git 凭据（credential helper=manager）也未完成认证，`git push` 无凭据。
- **本地动作**：新建独立项目目录 `ddpm-learning-lab`，`git init -b main`，建立 `configs/ src/ tests/ experiments/ report/ scripts/` 与 README、.gitignore、本日志；从 main 切出 `exp/ddpm-learning`。未写训练代码。
- **下一步**：等待 Phase 1 计划确认，并解决远端仓库创建与推送凭据。

## 2026-12-18 · Phase 0 决策记录

- 数据集用 MNIST（28×28，复用本地数据），不用 Fashion-MNIST（未缓存、下载有风险）。
- Baseline 方案（待确认）：T=1000、linear β 1e-4→0.02、ε 预测、EMA 0.995、UNet 宽度 32、batch 128、lr 2e-4、2500 steps、seed 42。
- 评估协议：loss 只在同预测目标下比较；ε 与 x0 之间重点比较固定 checkpoint 采样网格；EMA on/off 用同一 checkpoint 的 EMA 权重 vs raw 权重采样。
- PDF 方案：复用 Pandoc 3.8 + HTML/CSS + Paged.js + Edge；图用 SVG 或 ≥200 dpi PNG；PyMuPDF 校验页数、书签、链接与溢出。

## 2026-12-18 · 仓库初始化与推送

- `taiyi021/ddpm-learning-lab` 已由用户创建为空仓库（默认分支 `main`，初始为空）。
- 本机 GCM 无登录账号，且 GitHub 连接器只读（创建/写文件均 403）。通过 `git credential-manager github login --browser --username taiyi021` 完成浏览器授权，账号 `taiyi021`。
- 推送结果：`main` 与 `exp/ddpm-learning` 均指向 `9d676b9616411a3887c0311459862b8bf28a870f`；已设置 upstream tracking。

## 2026-12-19 · Phase 1 · 最小 DDPM 训练链（最小可运行版本）

- **目标**：实现 linear β schedule、`q_sample`、ε-MSE loss、SmallUNet 与训练循环；用形状测试与单 batch overfit 验证数学实现和梯度链路，不做正式训练与采样。
- **对应公式**：
  - 前向闭式 $q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$，代码以 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$ 实现（`src/diffusion.py::q_sample`；数组下标 $i=t-1$，`t_idx∈[0,999]` 对应论文 $t\in[1,1000]$）。
  - 训练目标 $L_{\mathrm{simple}}=\mathbb E_{t,x_0,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|^2$（`training_loss`）。
  - 离散时间嵌入 $\text{Embedding}(1000,128)\to\text{MLP}$，残差块把 `temb` 投影后加到特征图。
- **新增文件**：`src/utils.py`、`src/diffusion.py`、`src/model.py`、`configs/phase1_smoke.json`、`tests/test_schedule.py`、`tests/test_shapes.py`、`tests/test_overfit_one_batch.py`、`scripts/run_phase1.sh`；产物 `experiments/phase1_smoke/{loss.csv,summary.json,command.txt}`。
- **配置**：seed=42；T=1000；linear β 1e-4→0.02；ε 预测；UNet base=32、time_dim=128、groups=8；batch=128；AdamW lr=2e-4、wd=1e-4、grad clip=1.0；overfit 200 步；log every 25。
- **命令**：`PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase1.sh`
- **失败与修复**：首次 `test_shapes.py` 报 `TypeError: forward() takes 2 positional arguments but 3 were given`；根因是 `d1/d2` 用 `nn.Sequential` 无法传递 `temb`。改为 `ResSeq(nn.Module)` 显式循环后通过；不改变公式和超参。
- **结果（实测）**：
  - `test_schedule`：β 端点 1e-4 / 0.02；`alpha_bar[0]=0.999900`，`alpha_bar[T]=4.03583072e-05`；`sqrt(1-alpha_bar_T)=0.999980`；`q_sample` 在 x0=0 时与闭式最大误差 0。
  - `test_shapes`：SmallUNet 共 **1,053,153** 参数（全部可训练，1.053M）；t=0/1/500/999 时输出 `[4,1,28,28]` 且有限；dummy loss 1.1046。
  - `test_overfit_one_batch`（cuda）：每 25 步 interval loss：0.3849 → 0.1278 → 0.0972 → 0.0813 → 0.0707 → 0.0667 → 0.0598 → 0.0550；首末比 0.1429（下降 85.7%）；200 步耗时 10.04 s（50.2 ms/step）；峰值显存 664.6 MB。单 batch 固定 128 张，seed=42。
- **注意**：`summary.json` 中 `git_commit_at_run=e75bab5` 是运行时的代码基线，本阶段代码随后另以 `feat: add minimal DDPM components and single-batch overfit test` 提交。
- **失败实验记录**：无训练失败；仅一次前向调用 bug 已在上方记录并修复。
- **可迁移方法**：先跑“形状 + 边界时间步 + 闭式数值检查 + 单 batch overfit”四道门槛，把环境/调用错误与模型/优化错误分开；单 batch overfit 只证明链路和可优化性，不证明泛化/生成质量。
- **下一步**：等待用户确认 Phase 2 计划后再写正式 baseline 训练循环（EMA、checkpoint、loss 曲线）。

## 2026-12-19 · Phase 2 · Baseline 小预算训练（linear β + ε + EMA）

- **目标**：在 MNIST 全训练集上跑 2500 步 baseline；加入 EMA、checkpoint 与 loss 记录；验证 checkpoint 可重新加载并前向。
- **对应公式 / 假设**：保持 Phase 1 的前向闭式与 $L_{\mathrm{simple}}$；EMA 为 $\theta_{\mathrm{ema}}^{(k+1)}=0.995\,\theta_{\mathrm{ema}}^{(k)}+0.005\,\theta^{(k+1)}$；baseline 目标噪声 $\epsilon\sim\mathcal N(0,I)$、时间 $t\sim\mathrm{Uniform}\{1,\dots,1000\}$。
- **新增文件**：`src/ema.py`（`ModelEMA`）、`src/train.py`（正式训练/EMA/checkpoint/摘要）、`configs/baseline_linear_eps_ema.json`、`tests/test_ema.py`、`scripts/run_phase2.sh`、`scripts/make_loss_curve.py`；产物 `experiments/baseline_linear_eps_ema/{loss.csv,summary.json,command.txt,loss_curve.svg}` 与 6 个 checkpoint（step 500/1000/1500/2000/2500、last；约 8.2 MB/个，`.gitignore` 排除）。
- **配置**：seed=42；T=1000；linear β 1e-4→0.02；ε 预测；SmallUNet base=32（1,053,153 参数）；batch=128；lr=2e-4；wd=1e-4；clip=1.0；EMA decay=0.995；steps=2500；log_every=25；ckpt_every=500。
- **命令**：`PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase2.sh`
- **单测**：`test_ema` 通过：decay=0.995 下常量权重不漂移；单步更新严格等于 $0.995w_{\mathrm{old}}+0.005w_{\mathrm{new}}$；2000 次更新后与常量模型最大差 $5.46\times10^{-5}$。
- **结果（实测）**：interval loss 0.3833（step25）→ 0.1252（50）→ 0.0957（75）→ 0.0807（100）→ 0.0710（125）→ … → 0.0277（2500，最低 0.0274）；下降 92.8%。训练耗时 169.80 s（67.9 ms/step），峰值显存 668.7 MB；EMA 更新 2500 次，EMA 与 raw 权重 L2 差异 1.753；最终 checkpoint 重载并做 t=0/500/999 前向通过。训练总耗时（不含 EMA 单测）约 2.8 分钟，与预估 3–4 分钟一致。
- **失败实验记录**：无失败。
- **可迁移方法**：训练过程固定数据/种子/日志间隔，checkpoint 以“模型+EMA+配置+更新数”整体保存；保存后用独立模型结构重载并做边界前向检查；摘要中记录 EMA 与 raw 的 L2 差异作为后续采样对照的前置信息。
- **下一步**：基于 `ckpt_last.pt`（step 2500）实现 DDPM 祖先采样（Phase 3），固定噪声种子输出 8×8 sample grid，并记录采样耗时；ablation 留到 Phase 4。
