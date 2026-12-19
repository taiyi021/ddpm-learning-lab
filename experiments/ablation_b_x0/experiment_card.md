# 实验卡片 · Ablation B：预测目标 ε → x0

| 项目 | 内容 |
|---|---|
| **Question** | 保持网络结构、schedule、预算与采样协议不变，只把预测目标从噪声 ε 换成干净图 $x_0$，训练和样本会怎样变化？ |
| **Hypothesis** | 直接预测 $x_0$ 与 ε 只差一个线性重参数化（同一时刻给定 $x_t$ 时一一对应），但 MSE 对时间的隐含权重不同：$x_0$ 目标在低噪声时刻权重相对更大；小预算下可能更早学出清晰笔画，同时 $x_0$ 预测需要裁剪/稳定处理，否则采样可能不稳。 |
| **Change（唯一变量）** | `prediction_type: "epsilon" → "x0"`；训练损失改为 $\|x_0-\hat x_0(x_t,t)\|^2$；采样时把网络输出 $\hat x_0$ 裁到 $[-1,1]$ 后用后验均值 x0 形式更新（与其它实验统一） |
| **Control** | 与 baseline 相同：seed=42、MNIST 28×28、T=1000 linear β、SmallUNet base=32（1,053,153 参数）、batch=128、lr=2e-4、wd=1e-4、clip=1.0、EMA decay=0.995、2500 steps；采样 seed=123、n=64、DDPM 祖先采样、$\sigma_t^2=\beta_t$、统一 `clip_denoised` |
| **Measure** | 参数、interval loss、训练耗时/峰显、采样耗时、$\hat x_0$ 裁剪比例、样本网格、样本统计、确定性检查 |

## 公式与配置 diff

```diff
-  "experiment": "baseline_linear_eps_ema",
+  "experiment": "ablation_b_x0",
-  "prediction_type": "epsilon",
+  "prediction_type": "x0",
-  "out_dir": "experiments/baseline_linear_eps_ema"
+  "out_dir": "experiments/ablation_b_x0"
```

- ε 参数化：$x_0=\dfrac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon_\theta}{\sqrt{\bar\alpha_t}}$（反推 $x_0$ 时除以 $\sqrt{\bar\alpha_t}$，小 $\bar\alpha_t$ 时需裁剪）；
- x0 参数化：网络直接输出 $\hat x_0$，训练损失 $L_{x_0}=\mathbb E\|x_0-\hat x_0(x_t,t)\|^2$；
- 两者关系（同一 $x_t,t$）：$\hat\epsilon_\theta=\dfrac{x_t-\sqrt{\bar\alpha_t}\hat x_0}{\sqrt{1-\bar\alpha_t}}$。注意训练 loss 的数值量纲与隐含 $t$ 权重不同，**不能直接与 ε-MSE 数值比较高低**。

## 结果

| 指标 | Baseline（ε 目标） | Ablation B（x0 目标） |
|---|---:|---:|
| 参数量 | 1,053,153 | 1,053,153 |
| interval loss（step 25） | 0.3833（噪声 MSE） | 0.3053（$x_0$ MSE，不可横比） |
| interval loss（step 2500） | 0.0277 | 0.1521（最低 0.1447，平台） |
| 训练耗时 | 169.8 s（67.9 ms/step） | 173.8 s（69.5 ms/step） |
| 峰值训练显存 | 668.7 MB | 668.7 MB |
| EMA-raw L2 差 | 1.753 | 1.319 |
| checkpoint 重载 | true | true |
| 采样耗时（n=64, T=1000，统一裁剪） | 9.20 s | 9.83 s |
| $\hat x_0$ 裁剪比例（全过程） | 0.2012（由 ε 反推后裁剪） | 0.2991（网络输出直接裁剪） |
| 样本 mean / std | −0.5391 / 0.5239 | −0.7508 / 0.5987 |
| 参考：MNIST 标准化像素 mean / std | −0.7387 / 0.6162 | −0.7387 / 0.6162 |

配对采样图：`experiments/ablation_b_x0/compare_eps_vs_x0.png`（左 ε baseline，右 x0；同 seed=123）。
训练曲线：`experiments/ablation_b_x0/loss_curve.svg`。

## Interpretation（先现象后结论）

- 训练：x0 loss 从 0.3053 降到 0.1521 后进入平台；**该数值不能与 ε 的 0.0277 比较**（目标不同、时间权重不同）。训练速度/显存几乎一致（173.8 s vs 169.8 s，668.7 MB）。
- 采样（同协议同 seed）：x0 网格几乎每个格子都是清晰、结构完整的数字，灰色噪声块比 ε baseline 显著更少；样本统计 mean/std（−0.7508/0.5987）非常接近真实 MNIST（−0.7387/0.6162），而 baseline EMA 为（−0.5391/0.5239）。
- 数值稳定：x0 预测天然落在可能超出 $[-1,1]$ 的范围，本实验全过程 29.9% 的 $\hat x_0$ 元素被裁到边界（高于 ε 路径反推后的 20.1%），但裁剪后采样稳定且结果更好。这说明“裁剪 + 稳定后验均值形式”是 x0 参数化可用的关键；若不裁剪（或直接套 ε 形式放大误差），容易在末段噪声大时产生饱和/异常样本。
- 为什么 x0 在这里看起来更好？一个合理猜测是 $x_0$ 目标在低噪声时刻（小 $t$）权重更大，直接约束像素级重建，使 2500 步小预算下更快形成清晰笔画；但这是事后解释，需多 seed/FID/KID/更长训练验证，且不同数据尺度/归一化下需重新检查。
- **结论克制**：单 seed、单 checkpoint、64 张的定性对照；在本设置下 x0 预测明显优于 ε（与 D/A 一样），但不应外推为普遍结论；同时必须记录裁剪比例与数值稳定策略。

## Transfer（迁移到其他 DDPM 实验）

- 换预测目标时，**不要直接比训练 loss 数值**；比较同预算 checkpoint 的配对样本、裁剪/数值统计，必要时算 FID/KID。
- 采用 x0 参数化时，要在采样中发现并处理数值不稳定：优先“每步裁 $\hat x_0\in[-1,1]$ + x0 形式后验均值”，并记录裁剪比例；训练中也要检查 pred 分位数，必要时加约束/加权。
- 研究参数化差异时，把采样器实现细节（裁剪位置、后验均值形式、噪声策略）固定并写进实验卡，避免把采样器差异误算成目标函数差异。
