# DDPM Learning Lab

> 通过一个可复现的小实验，同时训练三件事：**能审阅和验证 AI 写的代码**、**会做单变量 ablation 并解释结果**、**沉淀可迁移的 DDPM 实验方法**，最终给出一份可打印的学习报告 PDF。

- 仓库地址：<https://github.com/taiyi021/ddpm-learning-lab>
- 工作分支：`exp/ddpm-learning`（从 `main` 切出；不直接 push main）
- 最终报告：`report/ddpm_learning_report.pdf`

## 当前状态（Phase 2 完成，Phase 3 待确认）

- [x] Phase 0：环境、设备、已有数据、PDF 工具链、仓库状态只读检查
- [x] Phase 1：最小可运行 baseline（单 batch 过拟合 / 形状测试）
- [x] Phase 2：baseline 小预算训练（2500 steps，EMA，checkpoint，loss 曲线）
- [ ] Phase 3：采样与固定种子的 sample grid
- [ ] Phase 4：逐项 ablation（每项单独 commit）
- [ ] Phase 5：生成 PDF 模板并填入真实结果
- [ ] Phase 6：PDF 排版审阅与修复

> Phase 2 结果（`experiments/baseline_linear_eps_ema/`）：2500 步、batch=128、lr=2e-4、EMA decay=0.995；interval loss 0.3833 → 0.0277（下降 92.8%，最低 0.0274）；训练耗时 169.8 s（67.9 ms/step），峰值显存 668.7 MB；EMA 更新 2500 次，EMA 与 raw 参数 L2 差异 1.753；最终 checkpoint 重载与边界时间步前向检查通过。checkpoint 文件约 8.2 MB/个（共 6 个），已被 `.gitignore` 排除；曲线与日志已入库。

![baseline loss curve](experiments/baseline_linear_eps_ema/loss_curve.svg)

> 远端仓库已创建，`main` 与 `exp/ddpm-learning` 已推送并追踪 `origin`；初始化提交 `9d676b9`（本地与远端一致）。GitHub 连接器仅只读，推送通过本机 Git Credential Manager（账号 `taiyi021`）。

## 计划中的实验矩阵

统一控制：MNIST 28×28 灰度、seed=42、T=1000、batch=128、lr=2e-4、AdamW、2500 steps；固定 checkpoint 用 DDPM 祖先采样 64 张（固定噪声种子）。

| 实验 | 唯一改动 | 预测目标 | EMA | UNet 宽度 |
|---|---|---|---|---|
| Baseline（E0） | linear schedule（β: 1e-4→0.02） | ε | on（0.995） | 32 |
| Ablation A | linear → cosine（s=0.008，β≤0.999） | ε | on | 32 |
| Ablation B | 预测目标 ε → x0 | x0（注意裁剪与数值稳定） | on | 32 |
| Ablation C | EMA on → off（同一 baseline checkpoint，raw vs EMA 权重采样） | ε | off（对照） | 32 |
| 可选 D | 宽度 32 → 48 | ε | on | 48 |

## 目录结构

```text
ddpm-learning-lab/
├── README.md
├── experiment_log.md       # 按阶段记录命令、结果、失败与修复
├── configs/                # JSON 配置（baseline 与 ablation）
├── src/                    # diffusion / model / ema / data / train / sample / utils
├── tests/                  # schedule、形状、单 batch 过拟合测试
├── experiments/            # 每次运行的日志、指标、采样图、实验卡片
├── report/                 # ddpm_learning_report.pdf 与源文件
└── scripts/                # 构建与运行脚本
```

## 环境与数据（Phase 0 实测）

- Windows 10，Python 3.9.25（`D:\conda_envs\pytorch\python.exe`）
- torch 2.8.0+cu128，torchvision 0.23.0+cu128，CUDA 可用
- GPU：NVIDIA GeForce RTX 3060 Laptop，6 GB 显存
- 数据：MNIST 原始 idx 文件已在 `D:\迅雷下载\2026-12-14-00-42-00\ddpm_handbook\data\MNIST\raw`（复用，不重复下载）
- PDF 管线：Pandoc 3.8 + HTML/CSS + Paged.js + Edge headless（复用 `ddpm-math-selfstudy` 的构建思路）；无 XeLaTeX / Quarto / Typst

## 复现命令

```bash
cd ddpm-learning-lab
PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase1.sh
```

Phase 1 产物：`experiments/phase1_smoke/loss.csv`、`experiments/phase1_smoke/summary.json`、`experiments/phase1_smoke/command.txt`。

```bash
# Phase 2：EMA 单测 + baseline 2500 步训练（约 3 分钟，RTX 3060 Laptop）
PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase2.sh

# 可选：由 loss.csv 重新生成 SVG 曲线
"D:/conda_envs/pytorch/python.exe" scripts/make_loss_curve.py \
  --csv experiments/baseline_linear_eps_ema/loss.csv \
  --out experiments/baseline_linear_eps_ema/loss_curve.svg
```

Phase 2 产物：`experiments/baseline_linear_eps_ema/{loss.csv,summary.json,command.txt,loss_curve.svg,ckpt_step0500..2500.pt,ckpt_last.pt}`。
