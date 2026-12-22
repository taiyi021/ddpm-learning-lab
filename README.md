# DDPM 实验与消融讲义（MNIST · PyCharm / Notebook / AI 协作）

面向新手的 **DDPM（Denoising Diffusion Probabilistic Models）** 学习仓库：手写可运行的基础训练与采样循环，完成 **5 组消融实验**，并提供 **PyCharm（专业版与社区版）零基础教学、Notebook 教学、AI 协作工作流、核心代码默写练习**，以及一份 70 页、面向平板阅读的中文 PDF 讲义 **[`docs/DDPM_实验与消融讲义.pdf`](docs/DDPM_实验与消融讲义.pdf)**。

> 分支：`feat/ddpm-ablation-pycharm-course` ｜ 核心代码用 `【核心必看：需理解并能自己敲出】` 标注，外围工程用 `【外围工程：AI生成，了解调用接口即可】` 标注。

## 打开仓库后先看什么（按顺序）

| 顺序 | 文件 | 为什么先看 |
|---|---|---|
| 1 | `docs/DDPM_实验与消融讲义.pdf` | 70 页讲义：学习地图与时间规划 → PyCharm 手把手 → AI 协作 → 公式×代码逐行对照 → 基础结果 → 5 组消融 → 易错点与自测 |
| 2 | `ddpm_walkthrough.ipynb` | 主教学 Notebook（已带运行结果）：数学直觉 → 核心代码 → 运行输出，可直接 Run All |
| 3 | `src/diffusion.py`、`src/model.py`、`src/train.py` | 只看带 **【核心必看】** 的段落；其余标了 **【外围工程】** 的可以略读 |
| 4 | `practice_core.py` / `ddpm_core_practice.ipynb` | 6 道核心默写题（带自动检查），合上资料自己敲 |
| 5 | `outputs/baseline/`、`outputs/ablation/` | 真实运行结果：基础实验 6 张图 + 消融对比表、叠加 loss 曲线、同种子并排样本图 |

## 30 秒快速开始

```bash
# 0) 安装依赖（建议在 PyCharm 的 venv 或 conda 环境里执行；详见讲义第 2 章）
python -m pip install -r requirements.txt

# 1) 环境与公式自检（约几秒，应输出 ALL TESTS PASSED）
python tests/test_ddpm.py

# 2) 基础实验：训练 16 epoch（RTX 3060 约 11 分钟）+ 采样绘图（约 1 分钟）
python -m src.train  --config baseline
python -m src.sample --config baseline

# 3) 5 组消融（约 20 分钟；已有 checkpoint 的训练型实验会自动跳过，只剩采样与汇总）
python -m src.ablation

# 4) 教学 Notebook 与默写练习
jupyter notebook          # 社区版：浏览器打开 ddpm_walkthrough.ipynb / ddpm_core_practice.ipynb
python practice_core.py   # 纯 .py 默写版（PyCharm 右键 Run 也可）
```

- **没有 GPU**：`configs/experiments.json` 中 `"device": "auto"` 会自动回退 CPU；建议先 `python -m src.train --config baseline --epochs 1` 或把 `train.epochs` 改小跑通流程。
- **PyCharm 一键入口**：打开根目录 `main.py`，把顶部 `RUN_TARGET` 改成 `"baseline"` / `"ablation"` / `"all"` 后右键 Run；等价命令 `python main.py --target baseline`。
- **只跑某一组消融**：`python -m src.ablation --only time_embedding`、`--only reverse_noise`、`--only cosine_schedule --force`、`--report-only`、`--list`；也可以直接右键 `src/ablation.py`。
- **社区版无法在 PyCharm 里运行 `.ipynb`**：在 PyCharm Terminal 执行 `jupyter notebook`，按日志里的 `http://localhost:8888/?token=...` 在浏览器打开；`.py` 仍在 PyCharm 里编辑运行。专业版可直接双击 `.ipynb` 选择内核运行。两种方式的逐步说明与常见报错见讲义第 2.5、2.8 节。

## 核心 vs 外围（你要掌握到什么程度）

| 文件 / 模块 | 角色 | 标记 | 要求 |
|---|---|---|---|
| `src/diffusion.py` | 调度表 `make_beta_schedule`、`q_sample`、`p_step`、`p_sample_loop` | 【核心必看】 | 能默写 6 个核心点，能说清每行对应哪个公式 |
| `src/model.py` | `SinusoidalTimeEmbedding.forward`、`ResBlock.forward`、`TinyUNet.forward` | 【核心必看】 | 能默写时间编码，讲清时间嵌入注入位置与 U 型结构 |
| `src/train.py` | `train_experiment` 内层训练循环（注释 ①–⑦） | 【核心必看】 | 能默写一个 batch 的完整训练步骤 |
| `configs/experiments.json`、`src/config.py` | 全部超参数与 9 个实验配置（baseline + 8 个消融配置） | 【外围工程】 | 知道改哪个字段、怎么用 `--only` 切换 |
| `src/data.py`、`utils.py`、`metrics.py`、`visualize.py`、`sample.py`、`ablation.py`、`main.py` | 数据、种子、指标、画图、采样流程、消融批量运行与汇总、一键入口 | 【外围工程】 | 会调用、会看输出、能让 AI 改 |
| `ddpm_walkthrough.ipynb`、`ddpm_core_practice.ipynb`、`practice_core.py` | 教学 Notebook、6 题默写（Notebook 版与 `.py` 版） | 混合 | Run 一遍；6/6 通过并能白纸重写 |

## 实验结果摘要（本机实测）

环境：Windows 10 · Python 3.9.25 · PyTorch 2.8.0+cu128 · NVIDIA RTX 3060 Laptop 6 GB（`D:/conda_envs/pytorch/python.exe`）。

### 基础实验（`outputs/baseline/`，16 epoch）

- TinyUNet 参数量 **2,204,833**；T=1000 线性 β∈[1e-4, 0.02]；batch 128；7,488 步；训练 **673.2 s（11.2 分钟）**
- 损失：前 20 步平均 **0.3552** → 最后 100 步平均 **0.0228**（下降 **93.6%**），最低单步 0.0139 @ 第 5,497 步
- 采样：64 张 1000 步耗时 **11.52 s**；逐 t 评估平均 MSE **0.0223**（$t=0$：0.220，$t=999$：0.00033）
- 图：`forward_noising.png`、`loss_curve.png`、`training_progress.png`、`loss_by_timestep.png`、`sampling_progress.png`、`samples.png`

| 前向加噪示意 | 训练损失曲线 | 反向去噪过程 | 64 张生成样本 |
|---|---|---|---|
| ![](outputs/baseline/forward_noising.png) | ![](outputs/baseline/loss_curve.png) | ![](outputs/baseline/sampling_progress.png) | ![](outputs/baseline/samples.png) |

### 5 组消融（`outputs/ablation/`，固定 seed=42 / batch=128 / 8 epoch=3,744 步；采样 64 张 seed=123）

| 组 | 实验 | 唯一改动 | 最终 loss | 训练/采样耗时 | 清晰度 | 对比度 | 多样性 | 低对比图 |
|---|---|---|---:|---|---:|---:|---:|---:|
| 基线 | `baseline_8ep` | — | 0.0245 | 294.5 / 11.30 s | 0.192 | 0.263 | 9.16 | 0 |
| ① 时间步条件 | `no_time_embedding` | `model.use_time_embedding=false` | 0.0258 | 292.1 / 10.43 s | 0.221 | 0.264 | 9.66 | 0 |
| ② 噪声调度 | `cosine_schedule` | `diffusion.schedule=cosine` | 0.0410 | 304.4 / 11.28 s | 0.173 | 0.265 | 8.93 | 0 |
| ③ 反向采样噪声 | `sampling_deterministic` | 每步 $z\equiv0$ | 0.0245（沿用） | — / 10.07 s | 0.025 | 0.045 | 0.90 | **64** |
| ③ 反向采样噪声 | `sampling_noisy_last` | 末步用 `alpha_bar[-1]` 加噪 | 0.0245（沿用） | — / 10.81 s | 1.026 | 0.328 | 12.61 | 0 |
| ④ 采样步数 | `sampling_steps_200` | 均匀跳步 200 步 | 0.0245（沿用） | — / 2.17 s | 0.186 | 0.265 | 9.13 | 0 |
| ④ 采样步数 | `sampling_steps_50` | 均匀跳步 50 步 | 0.0245（沿用） | — / 0.54 s | 0.184 | 0.259 | 9.05 | 0 |
| ⑤ 预测目标 | `predict_x0` | `model.prediction_type=x0` | 0.1476* | 291.3 / 10.83 s | 0.204 | 0.267 | 9.38 | 0 |

> `*` 预测目标是 $x_0$，loss 与 ε 目标不可直接比较；采样型实验（③④）沿用 `baseline_8ep` 权重；“清晰度 = 平均 |Laplacian|”等只是代理指标，噪声会抬高它，必须结合并排图判断。完整字段见 `outputs/ablation/comparison_table.csv`，逐组结论见 `outputs/ablation/conclusions.md` 与讲义第 6 章。

**五组结论（简短版）**

1. **反向采样随机项 & 最后一步不加噪：影响最剧烈（决定性）。** 每步去掉 $z$ 后 64/64 张图变成近空白（对比度 −83%）；最后一步误用 `alpha_bar[-1]` 使方差≈1，数字被强噪声覆盖。两者都只差 1–3 行代码。
2. **时间步条件：影响很大。** 去掉后参数只少 9.2%、loss 只升 5.3%，但同种子样本出现纯噪声团与类别重复、饱和度 0.884→0.750；清晰度反而“升高”是噪声伪影。
3. **采样步数：可调的速度–质量旋钮。** 200 步 5.2× 加速且质量基本无损（推荐默认折中）；50 步 21× 加速但出现断裂、重影、多余笔画。
4. **噪声调度 / 预测目标：本 8-epoch 小预算下差异较小。** 余弦 β 的 loss 更高源于训练难度分布改变（不可直接比），样本仍可辨认但未显优势；预测 $x_0$ 需 `clamp` 与 ε 换算，质量大致同档、个别样本更碎，其 loss 与 ε 目标不可直接比。

| loss 曲线叠加 | 时间步条件 | 反向采样噪声 | 采样步数 | 预测目标 | 指标总览 |
|---|---|---|---|---|---|
| ![](outputs/ablation/loss_curves_overlay.png) | ![](outputs/ablation/samples_time_embedding.png) | ![](outputs/ablation/samples_reverse_noise.png) | ![](outputs/ablation/samples_sampling_steps.png) | ![](outputs/ablation/samples_prediction_target.png) | ![](outputs/ablation/metrics_overview.png) |

（另有 `samples_beta_schedule.png` 在 `outputs/ablation/` 中。）

## 目录结构

```text
ddpm-learning-lab/
├── README.md
├── requirements.txt
├── main.py                       # 一键入口：RUN_TARGET = baseline | ablation | all
├── ddpm_walkthrough.ipynb        # 主教学 Notebook（已执行，带图与输出）
├── ddpm_core_practice.ipynb      # 核心默写练习（6 题 TODO + 自检单元格）
├── practice_core.py              # 同一组 6 题的纯 .py 版（右键 Run）
├── configs/experiments.json      # 统一配置：baseline + 5 组消融（8 个实验配置）
├── src/
│   ├── diffusion.py              # ★ 调度表、q_sample、p_step、p_sample_loop（跳步/反向模式/预测目标）
│   ├── model.py                  # ★ 时间嵌入、ResBlock、TinyUNet（use_time_embedding 开关）
│   ├── train.py                  # ★ 训练循环 ①~⑦ + 外围日志/保存/快照
│   ├── sample.py                 # 加载权重、基础图表、generate_samples（消融复用）
│   ├── ablation.py               # 5 组消融：训练/采样 → 对比表、loss 叠加、并排图、指标总览
│   ├── config.py                 # 配置读取与 overrides 合并
│   ├── data.py、utils.py         # MNIST [-1,1] 归一化、种子/设备/路径
│   ├── metrics.py                # 图像质量代理指标（sharpness/contrast/diversity/saturation）
│   └── visualize.py              # 全部 matplotlib 绘图
├── tests/test_ddpm.py            # 调度/闭式/后验恒等式/跳步/last step/x0 等价/配置 自检
├── scripts/run_all.sh            # 一键：自检 → 基础实验 → 消融
├── outputs/
│   ├── baseline/                 # 6 张图 + loss.csv/loss_by_timestep.csv + 2 个 metrics JSON（checkpoint.pt 不入库）
│   └── ablation/                 # 8 个实验目录 + comparison_table.csv/.md + conclusions.md + 5 张并排图 + 叠加图 + 总览图
└── docs/
    ├── DDPM_实验与消融讲义.pdf    # 70 页 PDF 讲义（MathML 公式、代码高亮、无截断）
    └── handout_src/              # 讲义源文件与构建脚本（handout.md、style.css、5 张 SVG、build/render/verify）
```

## 复现性与说明

- **随机种子**：训练 seed=42（`set_seed` 同时固定 Python/NumPy/PyTorch CPU/CUDA）；采样用独立 CPU `torch.Generator`（前向示意 7、最终样本 123、去噪过程 321、训练快照 777、逐 t 评估 999、消融样本 123），保证同 seed 在 CPU/GPU 上轨迹一致。
- **checkpoint 不入库**：`outputs/**/checkpoint.pt` 被 `.gitignore` 忽略（baseline 约 8.8 MB，8 epoch 消融约 8.8 MB/个）；运行训练或消融即可重新生成。仓库已提交全部图片、CSV、指标 JSON。
- **已知局限**：模型仅 2.2 M 参数、8/16 epoch 预算，生成样本仍有少量粘连、断裂、鬼画符；质量指标是 Laplacian 等代理，不是 FID；消融结论只在这个轻量设置下成立（尤其余弦调度与 $x_0$ 预测在大预算下可能不同）。
- **重建 PDF 讲义（可选）**：需要 Pandoc 3.x、Node.js 18+、Edge/Chrome 以及 `puppeteer-core`（`cd docs/handout_src && npm install`）。命令见讲义附录 B.4。
- **AI 协作**：讲义第 3 章给出五步循环（说清需求 → AI 生成/修改 → 你审 diff → 跑自检与实验 → 对照结果迭代）、五个可复用提示词模板（含附录 C 速抄卡）与“五个审查检查点”。外围工程可放心交给 AI；核心的 6 个片段请先用 `practice_core.py` / `ddpm_core_practice.ipynb` 自己敲一遍。
