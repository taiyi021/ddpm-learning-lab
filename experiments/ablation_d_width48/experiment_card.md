# 实验卡片 · Ablation D：加宽 UNet（base_channels 32 → 48）

| 项目 | 内容 |
|---|---|
| **Question** | 在相同数据、步数和采样协议下，把 SmallUNet 加宽是否能改善采样质量？代价多大？ |
| **Hypothesis** | 更宽的通道提升模型容量，理论上应降低训练 loss 并让样本笔画更完整；但小预算下收益可能有限，耗时会明显上升。 |
| **Change（唯一变量）** | `model.base_channels: 32 → 48`（其余配置与 baseline 完全一致；配置名/输出目录同步改名） |
| **Control** | 相同 seed=42、相同 MNIST 28×28 标准化、相同数据顺序、T=1000 linear β、ε 预测、batch=128、lr=2e-4、wd=1e-4、clip=1.0、EMA decay=0.995、2500 steps；采样同一噪声种子 seed=123、n=64、DDPM 祖先采样、$\sigma_t^2=\beta_t$、统一 `clip_denoised`（每步裁 $\hat x_0\in[-1,1]$ 后按 x0 形式后验均值采样）、使用 EMA 权重 |
| **Measure** | 参数量；每 25 步 interval loss；训练耗时/峰值显存；采样耗时；同种子 8×8 采样网格与参数统计；不做 FID/KID（小预算不可靠） |

## 配置 diff 摘要

```diff
-  "experiment": "baseline_linear_eps_ema",
+  "experiment": "ablation_d_width48",
-    "base_channels": 32,
+    "base_channels": 48,
-  "out_dir": "experiments/baseline_linear_eps_ema"
+  "out_dir": "experiments/ablation_d_width48"
```

除名称/输出目录外，唯一有效改动是 `base_channels`。

## 结果

| 指标 | Baseline（width 32） | Ablation D（width 48） | 变化 |
|---|---:|---:|---:|
| 参数量 | 1,053,153（1.053M） | 2,109,009（2.109M） | 2.00× |
| 首个 interval loss（step 25） | 0.3833 | 0.3016 | 初始值不同（初始化分布随宽度变化） |
| 最终 interval loss（step 2500） | 0.0277 | 0.0259 | −6.5% |
| 最低记录 loss | 0.0274 | 0.0256 | — |
| loss 降幅（首个→最终） | 92.8% | 91.4% | — |
| 训练耗时 | 169.8 s（67.9 ms/step） | 254.1 s（101.7 ms/step） | 1.50× |
| 峰值训练显存 | 668.7 MB | 999.2 MB | +330.5 MB |
| 采样耗时（n=64, T=1000，统一裁剪采样） | 9.20 s（9.2 ms/step） | 15.13 s（15.13 ms/step） | 1.64× |
| 采样 $\hat x_0$ 裁剪比例 | 0.2012 | 0.2064 | — |
| 峰值训练显存 | 668.7 MB | 999.2 MB | +330.5 MB |
| EMA 与 raw L2 差 | 1.753 | 1.943 | — |
| 采样统计 mean / std | −0.5391 / 0.5239 | −0.6347 / 0.5398 | — |
| checkpoint 重载检查 | true | true | — |

配对采样见图：`experiments/ablation_d_width48/compare_width32_vs_width48.png`（左 width 32，右 width 48；同一 seed=123）。

## Interpretation（先看现象，结论保持克制）

- 同 budget 下 width 48 把最终训练 loss 从 0.0277 降到 0.0259（边际收益较小），代价是参数 2×、训练时间 1.5×、训练显存 +约 330 MB、采样时间 1.64×。
- 统一裁剪采样后的配对网格上，width 48 的多数数字轮廓更完整、灰色噪声块更少（例如左图第 1 行第 3/6 列、第 3 行第 3 列、第 4 行第 2 列等噪声样本，在右图对应位置变成更清楚的数字笔画）；但仍有少量噪声/破碎样本，且这是单一种子 64 张的肉眼观察，不能作为统计显著结论。
- 不能仅凭训练 loss 更低下结论“样本一定更好”；小预算（2500 步、T=1000）下模型仍欠拟合，宽度收益有限，但 paired samples 上能看到可辨认的改善方向。

## Transfer（迁移到其他 DDPM 实验）

- 宽度是干净的单变量容量旋钮；扩展实验时先固定步数/seed/采样种子，成对比较参数量、时间、显存与同种子样本。
- 若算力/显存紧张（如 6 GB 显存），width 32 是更划算的 baseline；若样本笔画破碎是主要问题且训练 loss 仍偏高，再加宽并同时检查是否只是欠训练。
- 严谨结论需要多 seed 重复 + 更大预算 + FID/KID 或人工盲评；当前只支持“在本设置下可行、收益有限、成本明显上升”的工程判断。
