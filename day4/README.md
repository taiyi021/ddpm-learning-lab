# Day 4 · DDPM 闭卷达标包

> 对应 7 天计划第 4 天：**能分别写训练与采样循环，解释前向加噪、噪声预测与反向生成。**
> 本目录不再做新 ablation；所有材料只服务这一个目标。

## 1. 达标标准（闭卷 20 分钟，全部通过才算过）

| # | 验收项 | 通过标准 |
|---|---|---|
| 1 | 默写训练循环 | 空白纸写出 8 行以内核心：取 $x_0$ → 采 $t,\epsilon$ → 闭式 $x_t$ → 预测 $\epsilon_\theta$ → MSE → `zero_grad/backward/step` |
| 2 | 默写采样循环 | 空白纸写出 6 行以内核心：$x_T\sim N(0,I)$ → 倒序循环 → $\epsilon_\theta$ → $\mu_\theta$ → $t>1$ 加噪、$t=1$ 不加 → 裁剪 |
| 3 | 写出 4 个式子 | $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$；$L=\|\epsilon-\epsilon_\theta\|^2$；$\mu_\theta=\frac{1}{\sqrt{\alpha_t}}(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta)$；$x_{t-1}=\mu_\theta+\sqrt{\beta_t}z\ (t>1)$ |
| 4 | 讲清 3 件事 | 前向为什么有闭式；为什么预测噪声；反向为什么是一步步走 |
| 5 | 口试追问 | `oral_qa.md` 随机抽 5 题，每题 20–30 秒答出要点 |
| 6 | 代码验证 | `day4_fill_in.py` 5 处 TODO 独立补全并跑通；`day4_minimal.py` 能训练 + 采样出图 |

## 2. 文件清单

| 文件 | 用途 |
|---|---|
| `day4_minimal.py` | 单文件最小 DDPM：**只有训练循环与采样循环**（U-Net 直接复用 `src/model.py`，不重复第 3 天内容），公式与代码逐行对应 |
| `day4_fill_in.py` | 挖空练习：5 处核心 TODO（闭式、MSE、反向传播、$\mu_\theta$、$t>1$ 分支），填完可一键训练 20 步 + 采样 4 张 |
| `oral_qa.md` | 17 道追问 + 答案（A 前向加噪 / B 噪声预测 / C 反向生成 / D 训练 vs 采样）+ 闭卷检查表 |
| `out/day4_ckpt.pt` | `day4_minimal.py` 训练 2500 步的权重（仅用于采样演示，可删除重训） |
| `out/day4_samples.png` | 用 `day4_ckpt.pt` 采样的 4×4 网格 |
| `out/train_day4.log` | 2500 步训练与采样日志（loss 与耗时） |

## 3. 建议流程（约 3.5 小时）

1. **对照读（35 min）**：打开 `day4_minimal.py`，把每一行标注到 4 个公式上；合上文件，在纸上画两条数据流（训练 / 采样）。
2. **挖空练（35 min）**：做 `day4_fill_in.py` 的 5 个 TODO → 运行 `python day4_fill_in.py --steps 20 --n 4`，跑通即过。
3. **从零写（30 min）**：新建空白文件，不看公式，只参考 `SmallUNet` 接口，自己写出 `q_sample / train_loop / sample_loop`，跑 30 步 smoke（loss 应下降）。
4. **跑真实（35 min）**：`python day4_minimal.py train --steps 400`，再 `sample`，看 loss 与样本；对比 `out/` 里已跑好的 2500 步结果（loss 0.04 附近、16 张样本多数可辨认数字）。
5. **口试自测（40 min）**：`oral_qa.md` 遮答案逐题口述；答不上来的题回到对应代码行重看，再合上重讲。
6. **默写验收（20 min）**：用第 1 节表格 + 检查表，空白纸默写两循环 + 4 公式，写完再对照。

## 4. 运行命令

```bash
cd D:/迅雷下载/2026-12-14-00-42-00/ddpm-learning-lab/day4
PY="D:/conda_envs/pytorch/python.exe"

# 1) 最小实现：训练 400 步（约 30 s，RTX 3060）
"$PY" day4_minimal.py train --steps 400 --out out/day4_ckpt.pt

# 2) 采样 16 张（约 6 s）
"$PY" day4_minimal.py sample --ckpt out/day4_ckpt.pt --n 16 --out out/day4_samples.png

# 3) 也可直接加载主实验 baseline 权重采样
"$PY" day4_minimal.py sample --ckpt ../experiments/baseline_linear_eps_ema/ckpt_last.pt --n 16 --out out/from_baseline.png

# 4) 挖空练习（补完 5 个 TODO 后）
"$PY" day4_fill_in.py --steps 20 --n 4
```

## 5. 代码 ↔ 公式对照

| 代码位置（`day4_minimal.py`） | 对应公式 / 概念 |
|---|---|
| `make_schedule` | $\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{s\le t}\alpha_s$ |
| `q_sample` | $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$（闭式，任意 $t$ 一步） |
| `train_loop` ②〜⑤ | $t\sim U\{1..T\}$，$\epsilon\sim\mathcal N(0,I)$，$L=\|\epsilon-\epsilon_\theta(x_t,t)\|^2$，反传更新 |
| `sample_loop` 起点 | $x_T\sim\mathcal N(0,I)$ |
| `sample_loop` 均值行 | $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta)$ |
| `sample_loop` 分支 | $t>1$：$x_{t-1}=\mu_\theta+\sqrt{\beta_t}z$；$t=1$：$x_0=\mu_\theta$ |
| `SmallUNet`（`src/model.py`） | 第 3 天内容：输入 $(x_t,t)$，输出同形状的 $\epsilon_\theta$ |

## 6. 常见坑（写不出来时先查这里）

- 数组下标：论文 $t=1..T$，代码 `t_idx = t - 1`；`alphas_cumprod[t-1]` 是 $\bar\alpha_t$。
- 采样循环是 `for t in range(T, 0, -1)`，**不是**正序；$t=1$ 那一步不加噪声。
- $\sqrt{\beta_t}$ 是标准差；方差是 $\beta_t$（别写成 $\beta_t\epsilon$）。
- MSE 的目标是**真实噪声 $\epsilon$**，不是 $x_0$；$x_0$ 只是中间量（本包统一 $\epsilon$ 形式）。
- 采样前 `model.eval()` + `@torch.no_grad()`；训练前 `model.train()`。
- cosine schedule 尾部 $\beta$ 很大，eps 形式直接采样会不稳；那时用 $\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta)/\sqrt{\bar\alpha_t}$ 并裁剪到 $[-1,1]$（本包默认 linear，不需要）。

## 7. 与主实验的关系

- 之前 `experiments/` 里的 baseline 与 4 组 ablation 保留，作为「知道自己做过什么」的材料；Day 4 不再新增 ablation。
- 想回顾完整推导：`../DDPM从零掌握学习手册_例题自学版.pdf` 第 3–5 章。
- 想回顾实验报告：`report/ddpm_learning_report.pdf` 第 4–5 节（数学回顾、实验方法）。
