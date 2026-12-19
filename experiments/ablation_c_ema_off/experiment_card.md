# 实验卡片 · Ablation C：EMA on vs off（同一 checkpoint 采样对照）

| 项目 | 内容 |
|---|---|
| **Question** | 在同一训练结果上，采样时使用 EMA 权重（EMA on）相比直接使用 raw 训练权重（EMA off）是否有差别？ |
| **Hypothesis** | EMA 是训练权重的滑动平均，通常会平滑优化轨迹、减少噪声；在相同 checkpoint 与相同初始噪声下，预期 EMA 样本更干净，但小预算下差别可能很小。 |
| **Change（唯一变量）** | 采样权重来源：`ema`（EMA on）→ `model`（EMA off，raw 权重） |
| **Control** | **同一 baseline checkpoint** `experiments/baseline_linear_eps_ema/ckpt_last.pt`（step 2500）；模型、T=1000 linear β、seed=123、n=64、DDPM 祖先采样（统一 `clip_denoised`：每步把 $\hat x_0$ 裁到 $[-1,1]$ 后用 x0 形式的后验均值，$\sigma_t^2=\beta_t$）完全相同；不重新训练 |
| **Measure** | 采样网格（同 seed 配对）；采样耗时；$\hat x_0$ 裁剪比例；样本像素统计；EMA 与 raw 参数 L2 差（来自训练摘要） |

## 说明：为什么不需要重训

EMA 只在训练时维护一份权重滑动平均，不参与梯度更新；关闭 EMA 训练得到的 raw 权重与 baseline 的 raw 权重在相同 seed 下相同。因此最干净的对照是**同一 checkpoint 的两套权重**分别采样。

## 结果（统一裁剪采样后重测）

| 指标 | EMA on（采样 `ema` 权重） | EMA off（采样 `model` 原始权重） |
|---|---:|---:|
| checkpoint step | 2500 | 2500 |
| 参数量 | 1,053,153 | 1,053,153 |
| 采样耗时（n=64, T=1000） | 9.21 s（9.2 ms/step） | 9.28 s（9.28 ms/step） |
| 采样峰值显存 | 88.8 MB | 88.8 MB |
| $\hat x_0$ 裁剪比例（全过程） | 0.2012 | 0.3089 |
| 确定性检查（同 seed n=4 最大差） | 0.0 | 0.0 |
| 样本 mean / std | −0.5391 / 0.5239 | −0.6737 / 0.5848 |
| 参考：MNIST 标准化后像素 mean / std | −0.7387 / 0.6162 | −0.7387 / 0.6162 |

参数差异：训练结束时 EMA 与 raw 权重 L2 差为 **1.753**（`summary.json`）。
配对采样图：`experiments/ablation_c_ema_off/compare_ema_on_vs_off.png`（左 EMA on，右 EMA off，同 seed=123）。

## Interpretation（先现象后结论）

- 采样耗时几乎相同（9.21 vs 9.28 s）；EMA 只在训练时多维护一份权重，不增加采样成本。
- **与预期相反**：在这一个 2500 步小预算 checkpoint 上，EMA off（raw 权重）的采样网格里干净、可辨认的数字明显更多，灰色噪声块更少；EMA on 反而有更多噪声块。样本统计也支持这一方向：raw 的 mean/std（−0.6737/0.5848）比 EMA（−0.5391/0.5239）更接近 MNIST（−0.7387/0.6162）。
- **一个合理但尚未单独验证的解释**：decay=0.995 的有效窗口约 $1/(1-0.995)=200$ 步；2500 步时模型权重仍在变化，EMA 从随机初始化出发、滞后于快速改善的 raw 权重，因此平滑反而“拖后腿”。训练结束时 EMA-raw L2 差 1.753 也说明两者差距不小。
- **结论保持克制**：这是单 seed、单 checkpoint、64 张的定性对照，不能推出“EMA 永远有害”。它只说明**在这个短训练预算下，EMA 不是免费的提升，可能还不如 raw 权重**；严格结论需要多个 checkpoint（例如 500/1500/2500 步）和多 seed 重复，必要时再算 FID/KID。

## Transfer（迁移到其他 DDPM 实验）

- “EMA on/off” 应在同一 checkpoint 上比较两套权重，不需要重复训练，是最省算力的配对实验。
- 迁移到更长训练/更大模型时，EMA 的收益可能更明显；一定要同时报告 EMA decay（有效窗口 $1/(1-\lambda)$ 步）与总训练步数——当训练步数只相当于几个有效窗口时，EMA 仍强烈受初始化影响。
- 任何“采样器权重改动”对照都必须固定初始噪声种子、采样步数与采样器数值策略（如 `clip_denoised`），否则视觉差异不可归因。
