# 实验卡片 · Baseline E0：linear β + ε 预测 + EMA

| 项目 | 内容 |
|---|---|
| **Question** | 在选定的小预算下，最小教学型 DDPM 能否稳定训练并生成可辨认 MNIST 样本？作为所有单变量 ablation 的对照基准。 |
| **Hypothesis** | T=1000 linear β、ε 预测、SmallUNet(width 32) + EMA，2500 步应能把训练 loss 降到约 0.03 量级，采样能出现可辨认数字笔画；小预算下部分样本仍会是噪声/断裂。 |
| **Change** | 无（基准配置） |
| **Control** | seed=42；MNIST 60000 训练样本 28×28，标准化到 [−1,1]；T=1000，β 线性 1e-4→0.02；ε 预测；SmallUNet base=32、time_dim=128、groups=8（1,053,153 参数）；batch=128；AdamW lr=2e-4、wd=1e-4、grad clip=1.0；EMA decay=0.995；2500 steps；每 25 步记录 interval loss，每 500 步存 checkpoint |
| **Sampling protocol** | checkpoint `ckpt_last.pt`（step 2500），采样用 EMA 权重；DDPM 祖先采样 T=1000 步，$\sigma_t^2=\beta_t$；统一 `clip_denoised`：每步预测 $\hat x_0$ 并裁到 $[-1,1]$，再按 x0 形式后验均值反向一步；固定初始噪声 seed=123，n=64，输出 8×8 网格 |
| **Measure** | 参数量、interval loss、训练耗时、峰值显存、采样耗时、同种子网格、样本像素统计、确定性检查；无 FID/KID |

## 结果

- 训练：interval loss 0.3833（step 25）→ 0.0515（250）→ 0.0402（500）→ 0.0331（1000）→ 0.0295（1500）→ 0.0297（2000）→ 0.0277（2500）；最低 0.0274；首末下降 92.8%。
- 训练资源：169.8 s（67.9 ms/step），峰值显存 668.7 MB；EMA 更新 2500 次，EMA 与 raw 权重 L2 差 1.753；最终 checkpoint 重载与 t=0/500/999 前向检查通过。
- 采样：64 张耗时 9.20 s（9.2 ms/step，143.8 ms/image），峰值显存 88.8 MB；全过程 $\hat x_0$ 裁剪比例 0.2012；样本 mean −0.5391 / std 0.5239（参考：MNIST 标准化像素 mean −0.7387 / std 0.6162）；同 seed 两次 n=4 最大差 0.0。
- 样本图：`experiments/baseline_linear_eps_ema/sample_grid.png`；曲线：`loss_curve.svg`。

## Interpretation（先现象后结论）

- 训练链路稳定、loss 平滑下降并趋于平台（1500 步后约 0.028–0.030），说明在当前预算下优化已进入平台区，但平台不等于生成质量足够好。
- 统一裁剪采样网格中多数样本是可辨认的数字笔画（0–9 均可见），但灰色噪声块/断裂样本比后续 A/C/D 的一些采样图更多；作为基线这是 2500 步、约 1M 参数、T=1000 小预算的起点。
- 样本像素均值 −0.5391 明显高于 MNIST 的 −0.7387，提示生成样本整体偏亮、噪声底偏高（定性读法，仅作观察，不作为结论）。
- baseline 只是对照锚点，不给“生成质量好坏”的最终判定；后续单变量 ablation 都围绕它比较，且统一使用同一裁剪采样器与 seed=123。

## Transfer（迁移到其他 DDPM 实验）

- 先做单 batch overfit + 短训练，再确定 baseline 预算；记录 loss 平台、耗时、显存、同种子样本，作为所有 ablation 的公共对照。
- 固定采样种子、步数、采样器与权重（EMA），否则样本差异无法归因。
- 小预算时不要把“loss 低/曲线平滑”当作样本质量结论；需结合 paired samples，必要时再补 FID/KID 与多 seed。
