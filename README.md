# DDPM Learning Lab

> 通过一个可复现的小实验，同时训练三件事：**能审阅和验证 AI 写的代码**、**会做单变量 ablation 并解释结果**、**沉淀可迁移的 DDPM 实验方法**，最终给出一份可打印的学习报告 PDF。

- 仓库地址：<https://github.com/taiyi021/ddpm-learning-lab>
- 工作分支：`exp/ddpm-learning`（从 `main` 切出；不直接 push main）
- 最终报告：`report/ddpm_learning_report.pdf`（31 页，38 条书签，42 个内部链接）

## 当前状态：Phase 0–6 全部完成

- [x] Phase 0：环境、设备、已有数据、PDF 工具链、仓库状态只读检查
- [x] Phase 1：最小可运行 baseline（单 batch 过拟合 / 形状测试）
- [x] Phase 2：baseline 小预算训练（2500 steps，EMA，checkpoint，loss 曲线）
- [x] Phase 3：固定种子的 DDPM 祖先采样与 8×8 sample grid
- [x] Phase 4：4 组单变量 ablation（A cosine / B x0 / C EMA / D width 48），每项单独 commit
- [x] Phase 5：生成 PDF 并填入全部真实结果、图与实验卡片
- [x] Phase 6：PDF 校验（页数/书签/链接/越界/乱码/样张复查）与修复

## Day 4 闭卷达标包（目标对齐 7 天计划第 4 天）

见 [`day4/README.md`](day4/README.md)：只保留训练循环与采样循环的单文件实现 `day4/day4_minimal.py`、5 处挖空的默写练习 `day4/day4_fill_in.py`、17 道追问 `day4/oral_qa.md`。验收：闭卷写出两循环 + 4 个公式，并能解释前向加噪、噪声预测与反向生成。

## 实验结果总览

统一控制：MNIST 28×28 灰度 `[-1,1]`、seed=42、T=1000、batch=128、lr=2e-4、AdamW（wd=1e-4，clip=1.0）、2500 steps；采样为 DDPM 祖先采样，固定噪声 seed=123、n=64、8×8 网格、每步裁剪 $\hat x_0\in[-1,1]$。

| 实验 | 唯一改动 | 参数 | 训练耗时 | 末值 loss（同目标内可比） | 采样耗时 | $\hat x_0$ 裁剪比例 |
|---|---|---|---|---|---|---|
| Baseline E0 | linear β，ε，EMA on，width 32 | 1,053,153 | 169.8 s | 0.0277（噪声 MSE） | 9.21 s | 0.2012 |
| Ablation A | β schedule → cosine（s=0.008，β≤0.999） | 1,053,153 | 172.6 s | 0.0467（噪声 MSE） | 9.28 s | 0.1450 |
| Ablation B | 预测目标 ε → x0 | 1,053,153 | 173.8 s | 0.1521（x0 MSE，**不可**与 ε 横比） | 9.83 s | 0.2991 |
| Ablation C | EMA on → off（同一 baseline ckpt，raw 权重采样） | 1,053,153 | —（不重训） | — | 9.28 s | 0.3089 |
| Ablation D | width 32 → 48 | 2,109,009 | 254.1 s | 0.0259（噪声 MSE） | 15.13 s | 0.2064 |

主要观察（详见报告与各 `experiment_card.md`）：

- **A（cosine）**：配对采样明显更干净、裁剪比例更低；但训练 loss 数值高于 linear，因不同 schedule 的 ε-MSE 隐含时间权重不同，不能直接横比。
- **B（x0）**：配对采样中几乎所有格子都是清晰数字；裁剪比例 0.2991 高于 ε 的 0.2012，说明 `clip_denoised` 是 x0 参数化可用的关键。
- **C（EMA off）**：小预算（2500 步、decay=0.995 有效窗口约 200 步）下 raw 权重反而比 EMA 干净，EMA 仍带初始化滞后；结论限定在小预算，不外推。
- **D（width 48）**：参数 2.00×、训练 1.50×、采样 1.64×，末值 loss 从 0.0277 降到 0.0259（边际收益小），配对样本局部更完整但不构成统计结论。
- **失败/修复**：cosine 在无约束祖先采样下尾部方差放大发散 → 统一改为每步裁剪 $\hat x_0$ 的稳定协议后，全部对照重采；该修复本身就是一个可迁移方法点。

## 目录结构

```text
ddpm-learning-lab/
├── README.md
├── experiment_log.md       # 按阶段记录命令、结果、失败与修复
├── configs/                # baseline + 4 个 ablation 的 JSON 配置（唯一差异可 diff）
├── src/                    # diffusion / model / ema / data / train / sample / utils
├── tests/                  # schedule / cosine / 形状 / x0 目标 / EMA / 单 batch 过拟合
├── experiments/            # 每次运行的日志、指标、采样图、对照图、实验卡片
├── report/                 # ddpm_learning_report.pdf 与全部源文件、构建/校验脚本
└── scripts/                # 运行脚本、loss 曲线 / 对照图 / 汇总生成器
```

## 环境与数据（Phase 0 实测）

- Windows 10，Python 3.9.25（`D:\conda_envs\pytorch\python.exe`）
- torch 2.8.0+cu128，torchvision 0.23.0+cu128，CUDA 可用
- GPU：NVIDIA GeForce RTX 3060 Laptop，6 GB 显存
- 数据：MNIST 原始 idx 文件已在 `D:\迅雷下载\2026-12-14-00-42-00\ddpm_handbook\data\MNIST\raw`（复用，不重复下载）
- PDF 管线：Pandoc 3.8 + HTML/CSS + Paged.js + Edge headless（无 XeLaTeX / Quarto / Typst）；PyMuPDF 校验（`../.buildtools/pylibs`）

## 复现命令

```bash
cd ddpm-learning-lab
export PY="D:/conda_envs/pytorch/python.exe"
```

```bash
# Phase 1：schedule / 形状 / 单 batch overfit 三道门
PYTHON="$PY" bash scripts/run_phase1.sh

# Phase 2：EMA 单测 + baseline 2500 步训练（约 3 分钟）
PYTHON="$PY" bash scripts/run_phase2.sh

# Phase 3：baseline EMA 权重采样（seed=123，n=64）
"$PY" src/sample.py --ckpt experiments/baseline_linear_eps_ema/ckpt_last.pt --seed 123 --n 64

# Ablation A / B / D：仅配置文件不同，训练命令相同
"$PY" src/train.py --config configs/ablation_a_cosine.json
"$PY" src/train.py --config configs/ablation_b_x0.json
"$PY" src/train.py --config configs/ablation_d_width48.json

# Ablation C：同一 baseline checkpoint，用 raw 权重采样
"$PY" src/sample.py --ckpt experiments/baseline_linear_eps_ema/ckpt_last.pt --seed 123 --n 64 \
  --weights model --out-dir experiments/ablation_c_ema_off

# 汇总与图表（正文数字由 results 汇总）
"$PY" scripts/collect_results.py
"$PY" scripts/make_loss_curve.py --csv experiments/baseline_linear_eps_ema/loss.csv \
  --out experiments/baseline_linear_eps_ema/loss_curve.svg --title "…" --ylabel "区间平均 loss（噪声 MSE）"

# 构建最终 PDF 报告并自动校验
PYTHON="$PY" bash report/build_report.sh
```

产物：`experiments/<exp>/{loss.csv,summary.json,sample_grid.png,compare_*.png,experiment_card.md}`；最终 `report/ddpm_learning_report.pdf`。
