# DDPM 实验与学习讲义（MNIST · 轻量 PyTorch 实现）

一个为新手准备的 **DDPM（Denoising Diffusion Probabilistic Models）** 实验仓库：在 MNIST 上手写可运行的**训练循环**与**采样循环**，并配套一份 38 页、面向平板阅读的中文 PDF 讲义 [`docs/DDPM实验与讲义.pdf`](docs/DDPM实验与讲义.pdf)。讲义把每个核心模块按 **数学公式 → 直观解释 → 对应代码 → 实验图示** 的顺序展开，可与本仓库代码逐段对照。

> 主分支：`feat/ddpm-experiment-handout` ｜ 实验结果与讲义均已提交到仓库。

## 实验结果速览

- **环境**：Python 3.9.25 · PyTorch 2.8.0+cu128（CUDA 12.8）· NVIDIA GeForce RTX 3060 Laptop 6 GB（无 GPU 时自动回退 CPU）
- **模型**：`TinyUNet`，`base_channels=48`，`time_dim=192`，可训练参数 **2,204,833**（约 2.2 M）
- **训练**：MNIST 60,000 张训练图；批大小 128，16 个 epoch，共 **7,488 步**；AdamW，学习率 `2e-4`，权重衰减 `1e-4`，梯度裁剪 1.0
- **耗时**：**673.2 秒（约 11.2 分钟）**，约 89.9 毫秒/步（含每轮结束的固定噪声采样快照）
- **损失**：前 20 步平均 **0.3552** → 最后 100 步平均 **0.0228**（下降 **93.6%**）；全程最低单步 **0.0139**（第 5,497 步）
- **采样**：从 $x_T\sim\mathcal{N}(0,\mathbf{I})$ 反向迭代 1,000 步生成 64 张，耗时 **11.44 秒**（约 11.4 毫秒/步）
- **逐时间步评估**：固定 256 张测试图，1000 个 $t$ 的平均噪声预测 MSE 为 **0.0223**，与训练末段损失几乎一致（$t=0$ 时 0.220，$t=999$ 时 0.00033）

| 前向加噪示意 | 训练损失曲线 |
|---|---|
| ![前向加噪](outputs/forward_noising.png) | ![损失曲线](outputs/loss_curve.png) |

| 反向采样过程（8 个时间截面） | 64 张生成结果（8×8） |
|---|---|
| ![采样过程](outputs/sampling_progress.png) | ![生成样本](outputs/samples.png) |

更多图：`outputs/training_progress.png`（各 epoch 的固定噪声采样快照）、`outputs/loss_by_timestep.png`（不同时间步的损失差异）。

## 四个核心模块与代码

| 模块 | 要回答的问题 | 代码位置 | 产出 |
|---|---|---|---|
| ① 前向加噪 | 如何定义 $\beta_t,\alpha_t,\bar{\alpha}_t$ 并一步由 $x_0$ 采样 $x_t$？ | `src/diffusion.py`：`GaussianDiffusion.__post_init__`、`q_sample` | `outputs/forward_noising.png` |
| ② 噪声预测网络 | 如何让网络输入 $(x_t, t)$ 输出预测噪声 $\varepsilon_\theta$？ | `src/model.py`：`SinusoidalTimeEmbedding`、`ResBlock`、`TinyUNet` | 讲义图 3-1 |
| ③ 训练循环 | 每个 batch 如何采样 $t,\varepsilon$、算 $x_t$、MSE、反传？ | `src/train.py`：`train()` 内层循环（①–⑦ 注释编号） | `outputs/loss.csv`、`loss_curve.png`、`training_progress.png` |
| ④ 采样/反向生成 | 如何从 $x_T\sim\mathcal{N}(0,\mathbf{I})$ 逐步迭代到 $x_0$？ | `src/diffusion.py`：`p_sample`、`p_sample_loop`；`src/sample.py` | `outputs/sampling_progress.png`、`samples.png` |

核心公式（与代码变量一一对应，时间步为**代码下标** $t\in\{0,\dots,999\}$，对应论文 $t+1$）：

$$
q(x_t\mid x_0)=\mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}x_0,\ (1-\bar{\alpha}_t)\mathbf{I}\right),
\qquad
x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon
$$

$$
L_{\text{simple}}(\theta)=\mathbb{E}_{t,x_0,\varepsilon}\left[\left\|\varepsilon-\varepsilon_\theta(x_t,t)\right\|^2\right]
$$

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\varepsilon_\theta(x_t,t)\right),
\qquad
x_{t-1}=\mu_\theta+\sqrt{\tilde{\beta}_t}\,z,\quad
\tilde{\beta}_t=\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t
$$

（$t=0$ 为最后一步，直接返回 $\mu_\theta$，不再加噪声 $z$。）

## 快速开始

环境要求：Python ≥ 3.9，PyTorch ≥ 2.0、torchvision、matplotlib、numpy、Pillow（见 `requirements.txt`）。本仓库在 `D:/conda_envs/pytorch/python.exe`（Python 3.9 + torch 2.8.0+cu128）下实测通过。

```bash
# 1) 安装依赖
pip install -r requirements.txt

# 2) 公式 / 模型自检（无需 GPU，约几秒）
python tests/test_ddpm.py

# 3) 训练轻量 DDPM（首次运行自动下载 MNIST 到 data/；RTX 3060 约 11 分钟）
python -m src.train --config configs/default.json

# 4) 加载 outputs/checkpoint.pt：前向示意、采样 64 张、去噪过程、逐 t 损失（约 1 分钟）
python -m src.sample --config configs/default.json --checkpoint outputs/checkpoint.pt

# 或者一条命令串起来
bash scripts/run_all.sh python
```

**无 GPU 也能跑**：`configs/default.json` 中 `"device": "auto"` 会在没有 CUDA 时自动使用 CPU，无需改代码。CPU 训练会明显变慢，建议先把 `train.epochs` 调到 2–3 确认流程跑通；采样与绘图不受影响。也可以在命令行用 `--device cpu` 强制指定。

## 目录结构

```text
ddpm-learning-lab/
├── README.md
├── requirements.txt
├── configs/default.json       # 全部超参数：T、β 范围、模型宽度、epoch、seed、采样/评估设置
├── src/
│   ├── diffusion.py           # ★ β/α/ᾱ 调度表、q_sample、q_posterior_mean_variance、p_sample、p_sample_loop
│   ├── model.py               # ★ 正弦时间嵌入、ResBlock、TinyUNet、参数量统计
│   ├── data.py                # MNIST 加载与 [-1, 1] 归一化
│   ├── train.py               # ★ 训练循环、checkpoint、loss.csv、损失曲线与训练快照
│   ├── sample.py              # 加载 checkpoint，生成 forward/sampling/samples/loss-by-t 图表与指标
│   ├── visualize.py           # 全部 matplotlib 绘图函数（统一配色、中文字体）
│   └── utils.py               # 随机种子、设备、配置与 JSON 工具
├── tests/test_ddpm.py         # 调度表、前向公式、后验均值恒等式、最后一步不加噪、形状与可复现性
├── scripts/run_all.sh         # 自检 → 训练 → 采样 一键脚本
├── outputs/                   # 实验结果（见下表；checkpoint.pt 被 .gitignore 忽略，可本地重训生成）
├── docs/
│   ├── DDPM实验与讲义.pdf      # 平板友好 PDF 讲义（38 页）
│   └── handout_src/           # 讲义源文件：handout.md、style.css、SVG 示意图、构建/校验脚本
└── data/                      # MNIST 原始数据（不入库）
```

## 输出文件（`outputs/`）

| 文件 | 内容 | 讲义位置 |
|---|---|---|
| `forward_noising.png` | 同一张测试图“7”在 8 个时间步（0…999）下的加噪结果（固定同一份噪声） | 图 2-1 |
| `loss_curve.png` | 7,488 步训练损失：每步原始值 + 50 步滑动平均 + 后半程放大插图 | 图 3-2 |
| `training_progress.png` | 8 个代表性 epoch 结束时用固定噪声采样的 6 个样本 | 图 3-3 |
| `sampling_progress.png` | 4 个固定样本在 8 个时间截面的反向去噪过程 | 图 4-1 |
| `samples.png` | 最终模型采样的 64 张生成结果（8×8 网格，种子 123） | 图 4-2 |
| `loss_by_timestep.png` | 训练后模型逐 $t$ 的噪声预测 MSE（256 张固定测试图） | 图 5-1 |
| `loss.csv` | 每步训练损失（`step, epoch, loss`，7,488 行） | 图 3-2 数据源 |
| `loss_by_timestep.csv` | 每个 $t$ 的 `alpha_bar` 与评估 MSE（`t, alpha_bar, mse`） | 图 5-1 数据源 |
| `train_metrics.json` | 参数量、耗时、损失统计、各 epoch 平均损失、环境信息 | 表 1-2、5.2 节 |
| `sample_metrics.json` | 前向各 $t$ 指标、采样耗时与像素统计、去噪过程统计、逐 $t$ 损失摘要 | 表 2-2、4.4、5.2 节 |

`outputs/checkpoint.pt`（约 8.8 MB）不会提交到 Git，运行一次 `python -m src.train` 即可重新生成。

## 复现讲义 PDF（可选）

PDF 已随仓库提交（`docs/DDPM实验与讲义.pdf`）。如需修改讲义并重新生成，需要 Pandoc 3.x、Node.js 18+、Microsoft Edge 或 Chrome；在 `docs/handout_src` 下安装 `puppeteer-core`（`npm install`）后：

```bash
python docs/handout_src/make_diagrams.py     # 重新生成 overview.svg / unet.svg
python docs/handout_src/build.py             # Markdown + MathML → docs/handout_src/.build/handout.html
node   docs/handout_src/render_pdf.js        # Paged.js 分页 + Edge 无头打印 → docs/DDPM实验与讲义.pdf
python docs/handout_src/verify_pdf.py        # 校验 A4/页数/乱码/越界，并导出逐页 PNG 预览
```

若 `puppeteer-core` 不在默认查找路径，可设置环境变量 `PUPPETEER_CORE_PATH` 指向其模块目录。

## 复现性与已知局限

- **随机种子**：训练种子 42（`set_seed` 同时固定 Python、NumPy、PyTorch CPU/CUDA）；采样使用独立的 CPU `torch.Generator`：前向示意 7、最终样本 123、去噪过程 321、训练快照 777、逐 $t$ 评估 999，因此图 2-1、4-1、4-2 的生成结果与设备无关。
- **已知局限**：模型仅 2.2 M 参数、训练 7,488 步、未使用 EMA 或余弦调度，`samples.png` 中仍能看到少量笔画粘连、断裂的失败样本；本实验没有计算 FID/Inception Score 等分布级指标，讲义中的质量评估为定性观察 + 简单像素统计。
- **可继续尝试**：延长训练、余弦 $\beta$ 调度、EMA 权重、预测 $x_0$ / $v$、DDIM 少步采样、在 7×7 层加入自注意力（详见讲义 5.3 节与 6.1 节避坑清单）。

## 讲义与参考资料

- 讲义：[`docs/DDPM实验与讲义.pdf`](docs/DDPM实验与讲义.pdf)（38 页，A4，含目录/书签；公式为 MathML、代码带语法高亮并整体防截断、图表均带图注）
- Ho J, Jain A, Abbeel P. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020.
- Nichol A Q, Dhariwal P. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021.
- Song J, Meng C, Ermon S. *Denoising Diffusion Implicit Models*. ICLR 2021.
