# 实验卡片 · Ablation A：β schedule（linear → cosine）

| 项目 | 内容 |
|---|---|
| **Question** | 只把前向噪声 schedule 从 linear 换成 cosine，在相同数据、步数、模型和采样协议下，训练与样本会如何变化？ |
| **Hypothesis** | cosine schedule 让 $\bar\alpha_t$ 在中段下降更快、末端更平滑（避免 linear 在低噪声段浪费步数、末端突变），通常有更合理的 SNR 曲线；但 T=1000 小预算下不一定明显，且 cosine 尾部 $\beta_t$ 很大，采样器数值稳定性需要特别处理。 |
| **Change（唯一变量）** | `beta_schedule: linear → cosine`，并固定 `cosine_s=0.008` 与 $\beta_t\le0.999$ 截断（`beta_start/beta_end` 保留但 cosine 不使用；配置 diff 另含 experiment 名与 out_dir） |
| **Control** | 与 baseline 相同：seed=42、MNIST 28×28、T=1000、ε 预测、SmallUNet base=32（1,053,153 参数）、batch=128、lr=2e-4、wd=1e-4、clip=1.0、EMA decay=0.995、2500 steps；采样 seed=123、n=64、DDPM 祖先采样、$\sigma_t^2=\beta_t$、统一 `clip_denoised` 裁剪采样 |
| **Measure** | 参数量、interval loss、训练耗时/峰值显存、采样网格、采样耗时、$\hat x_0$ 裁剪比例、样本统计 |

## 公式与配置 diff

```diff
-  "experiment": "baseline_linear_eps_ema",
+  "experiment": "ablation_a_cosine",
-  "beta_schedule": "linear",
+  "beta_schedule": "cosine",
+  "cosine_s": 0.008,
-  "out_dir": "experiments/baseline_linear_eps_ema"
+  "out_dir": "experiments/ablation_a_cosine"
```

Cosine schedule（Nichol & Dhariwal 2021）：
$$\bar\alpha_t=\frac{f(t)}{f(0)},\quad f(t)=\cos^2\!\left(\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}\right),\quad \beta_t=1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}\ \text{（截断到}\le0.999\text{）},\ s=0.008.$$

实测数值：$\beta_1=4.13\times10^{-5}$，$\beta_T=0.999$（最后一个值被截断），$\bar\alpha_T=2.43\times10^{-9}$（linear baseline 为 $4.04\times10^{-5}$）。

## 结果

| 指标 | Baseline（linear） | Ablation A（cosine） |
|---|---:|---:|
| 参数量 | 1,053,153 | 1,053,153 |
| interval loss（step 25） | 0.3833 | 0.4532 |
| interval loss（step 2500） | 0.0277 | 0.0467 |
| 最低记录 loss | 0.0274 | 0.0464 |
| 训练耗时 | 169.8 s（67.9 ms/step） | 172.6 s（69.0 ms/step） |
| 峰值训练显存 | 668.7 MB | 668.7 MB |
| EMA 更新次数 / EMA-raw L2 差 | 2500 / 1.753 | 2500 / 1.171 |
| checkpoint 重载 | true | true |
| 采样耗时（n=64, T=1000，统一裁剪） | 9.20 s | 9.28 s |
| 采样 $\hat x_0$ 裁剪比例 | 0.2012 | 0.1450 |
| 样本 mean / std | −0.5391 / 0.5239 | −0.6096 / 0.5532 |
| 参考：MNIST 标准化像素 mean / std | −0.7387 / 0.6162 | −0.7387 / 0.6162 |

配对采样图：`experiments/ablation_a_cosine/compare_linear_vs_cosine.png`（左 linear baseline，右 cosine；同 seed=123）。
训练曲线：`experiments/ablation_a_cosine/loss_curve.svg`。

## 采样数值稳定性的重要踩坑（真实失败记录）

- 首次沿用 baseline 的无约束 ancestral 采样（直接 ε 形式 + 不裁剪，见 `sample.py --no-clip-denoised` 保留复现开关），cosine 模型生成大片饱和白色块/噪声。
- 根因：cosine 尾部 $\beta_t$ 极大（$\beta_T=0.999$，$\alpha_T=0.001$），最后几步中 $\mu$ 计算除以 $\sqrt{\alpha_t}=0.0316$，把 $\epsilon_\theta$ 的小误差放大约 30 倍；同时 $\sqrt{\beta_T}\approx1$ 的噪声继续注入，误差在尾部累积放大；$\bar\alpha_T=2.43\times10^{-9}$ 又使 $\hat x_0$ 反推除以极小 $\sqrt{\bar\alpha_T}$。
- 修复（对 baseline 与余弦统一使用）：每步先由 $\epsilon_\theta$ 反推 $\hat x_0$ 并裁到 $[-1,1]$（标准 DDPM `clip_denoised`），再用后验均值的 x0 形式
  $$\mu=c_1x_t+c_2\hat x_0,\qquad c_1=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},\quad c_2=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t},$$
  其中 $t=1$ 时 $c_1=0,c_2=1$。首步 $\bar\alpha_0=1$。修复后 cosine 采样正常（裁剪比例 0.1450，低于 baseline 的 0.2012）。

## Interpretation（先现象后结论）

- **不能直接比较两种 schedule 的训练 loss 数值**：ε-MSE 在不同 $\bar\alpha_t$ 下对各个 $t$ 的隐含权重不同（cosine 的 $\beta_t$ 在早期小、后期大，$t$ 均匀采样时平均 loss 数值自然偏高）。cosine 的 0.0467 > linear 的 0.0277 不代表 cosine “更差”。
- 在**同一采样协议、同一 seed**下，配对网格中 cosine 组明显更干净：多数格子是可辨认数字（连续数字、笔画更完整），灰色噪声块比 linear baseline 少很多；$\hat x_0$ 裁剪比例也更低（0.1450 vs 0.2012），样本 mean/std（−0.6096/0.5532）更接近 MNIST（−0.7387/0.6162）。
- 训练成本几乎相同（169.8 vs 172.6 s），但 cosine 尾部采样更敏感，必须配合 `clip_denoised` 等数值稳定措施；无约束采样会“爆炸”，不能把无约束采样结果当作 schedule 的效果。
- **结论克制**：单 seed、单预算、64 张样本的定性对照，显示在本设置下 cosine schedule 的样本质量方向明显更好；严格结论需多 seed/FID/KID 或多 checkpoint。

## Transfer（迁移到其他 DDPM 实验）

- 换 schedule 时，不要用训练 loss 数值跨 schedule 直接比高低；固定预算与采样协议，用 paired samples 或 FID/KID 比较，并说明 loss 的隐含时间权重差异。
- cosine schedule 必须检查尾部 $\beta_T$ 与 $\alpha_T$ 数值；若 $\beta_T$ 被截到 0.999，需配合 `clip_denoised` 或稳定后验均值形式，否则容易采出饱和/发散样本。
- 任何对 schedule 的改动都要先跑单测（$\beta$ 范围、$\bar\alpha_t$ 单调、$\bar\alpha_T$ 接近 0），再跑与 baseline 完全相同的训练/采样流程。
