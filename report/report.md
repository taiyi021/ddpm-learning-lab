<div class="cover">
<div class="cover-top">DDPM 学习实验 · 可复现技术报告</div>
<div class="cover-title">DDPM 小实验<br>Baseline 与单变量 Ablation</div>
<div class="cover-sub">MNIST · T=1000 · SmallUNet · EMA · 4 组单变量消融 · 配对采样协议</div>
<div class="cover-rule"></div>
<div class="cover-desc">用一份可复现的小实验，同时训练三件事：能审阅与验证 AI 写的代码；会做单变量 ablation 并解释结果；沉淀一套可迁移的 DDPM 实验方法。</div>
<div class="cover-meta">
<div><b>日期</b>2026-12-19</div>
<div><b>实验代码基线</b><a href="https://github.com/taiyi021/ddpm-learning-lab/tree/4e5d3a1">4e5d3a1</a>（分支 exp/ddpm-learning）</div>
<div><b>仓库</b><a href="https://github.com/taiyi021/ddpm-learning-lab">github.com/taiyi021/ddpm-learning-lab</a></div>
<div><b>环境摘要</b>Windows 10 · Python 3.9.25 · torch 2.8.0+cu128 · RTX 3060 Laptop 6 GB · CUDA 12.8</div>
<div><b>数据与预算</b>MNIST 28×28 ｜ T=1000 ｜ 2500 steps ｜ batch 128 ｜ 训练 seed 42 ｜ 采样 seed 123, n=64</div>
</div>
<div class="cover-foot">报告源文件与可复现构建脚本见 report/ ｜ 实验全部在 exp/ddpm-learning 分支，不直接 push main</div>
</div>

<div id="toc-placeholder"></div>

# 1 学习地图 {#sec-map .chapter}

::: {.keypoints}
**本节要点**

- 本实验只回答三个问题：小预算教学型 DDPM 能否跑通并生成可辨认样本？四个单变量改动各自带来什么变化、代价多大？哪些方法可以迁移到其他 DDPM 实验？
- 所有实验统一数据、seed、预算与采样协议；**Ablation C 是同一 checkpoint 的权重对照，不重新训练**。
- 阅读顺序：§2 数学回顾 → §3 实验方法 → §4 Baseline → §5–§8 四个 ablation → §9 失败踩坑 → §10 Checklist → §11 理解检查 → §12 复现信息 → 附录。
:::

::: {.map}
<div class="map-title">五步推导 · 实验与报告的关系</div>
<div class="map-row">
  <div class="map-box base"><b>0 · 前置数学</b>高斯 / 重参数化 / 条件概率 / KL</div>
  <div class="map-arrow">→</div>
  <div class="map-box base"><b>Baseline</b>linear β · ε 预测 · EMA on · width 32</div>
  <div class="map-arrow">→</div>
  <div class="map-box base"><b>固定 checkpoint</b>step 2500 · EMA 权重 · 采样器对比固定</div>
</div>
<div class="map-row">
  <div class="map-box abl"><b>A · β schedule</b>linear → cosine（§5）</div>
  <div class="map-box abl"><b>B · 预测目标</b>ε → x0（§6）</div>
  <div class="map-box abl"><b>C · EMA</b>on → off（§7）</div>
  <div class="map-box abl"><b>D · 模型宽度</b>32 → 48（§8）</div>
</div>
<div class="map-row">
  <div class="map-box"><b>证据</b>配对采样网格（seed 123） + 训练指标 + 资源代价</div>
  <div class="map-arrow">→</div>
  <div class="map-box"><b>解释</b>先列现象，再给公式与机制，标注不确定性</div>
  <div class="map-arrow">→</div>
  <div class="map-box"><b>迁移</b>每张实验卡的 Transfer + §10 Checklist</div>
</div>
:::

**实验矩阵（只改一个变量）**

| 编号 | 唯一改动 | 预测目标 | β schedule | EMA | UNet 宽度 | 训练预算 |
|---|---|---|---|---:|---:|---|
| E0 Baseline | —（对照） | ε | linear | on (0.995) | 32 | 2500 steps |
| Ablation A | linear → cosine（$s=0.008$） | ε | cosine | on | 32 | 2500 steps |
| Ablation B | ε → x0（采样裁剪 $\hat x_0$） | x0 | linear | on | 32 | 2500 steps |
| Ablation C | 采样权重 EMA → raw（同一 ckpt） | ε | linear | off（仅采样） | 32 | 不重训 |
| Ablation D | width 32 → 48 | ε | linear | on | 48 | 2500 steps |

::: {.callout .conclusion}
**读结果的三条约定**
1. **loss 只在同一目标、同一 schedule 下横比**；跨 schedule（§5）或跨预测目标（§6）时 loss 数值不可直接比较，主要看配对采样网格与数值统计。
2. **采样对照固定 seed=123、n=64、T=1000、$\sigma_t^2=\beta_t$、统一 `clip_denoised` 采样**；否则差异不可归因。
3. 全部为**单 seed、单 checkpoint、64 张**的定性证据；没有 FID/KID，不把肉眼观察包装成统计显著结论。
:::

# 2 DDPM 数学回顾 {#sec-math .chapter}

::: {.keypoints}
**本节要点**

- 前向：$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$，闭式高斯；$\epsilon$ 与 $x_t$ 一一对应。
- 训练：最小化噪声 MSE $L_{\mathrm{simple}}$ 来自 ELBO 中每个时刻高斯 KL 的化简；换 schedule / 换预测目标会改变时间的隐含权重。
- 反向：高斯后验均值 + 固定方差 $\sigma_t^2=\beta_t$；$\hat x_0$ 裁剪是 cosine / x0 参数化下必要的数值稳定措施。
:::

## 2.1 前向过程：闭式表达

单步加噪 $q(x_t\mid x_{t-1})=\mathcal N(\sqrt{\alpha_t}x_{t-1},\,\beta_t I)$，其中 $\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{s=1}^t\alpha_s$。用重参数化与独立高斯方差相加，可递推得任意时刻闭式：

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I), \tag{2.1}
$$

$$
q(x_t\mid x_0)=\mathcal N\!\left(\sqrt{\bar\alpha_t}x_0,\;(1-\bar\alpha_t)I\right). \tag{2.2}
$$

从式 (2.1) 还可反解出给定 $x_t,t$ 时的噪声与干净图关系（两者在给定 $x_t$ 时只差一个确定变换）：

$$
\hat\epsilon_\theta=\frac{x_t-\sqrt{\bar\alpha_t}\,\hat x_0}{\sqrt{1-\bar\alpha_t}},
\qquad
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon_\theta}{\sqrt{\bar\alpha_t}}. \tag{2.3}
$$

**Cosine schedule（Ablation A）**：$\bar\alpha_t=f(t)/f(0)$，$f(t)=\cos^2\!\big(\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}\big)$，$\beta_t=1-\bar\alpha_t/\bar\alpha_{t-1}$ 截断到 $\le0.999$，$s=0.008$。本实验实测 $\bar\alpha_T$：linear 为 $4.04\times10^{-5}$，cosine 为 $2.43\times10^{-9}$；cosine 的 $\beta_T=0.999$。

## 2.2 训练目标：从 ELBO 到噪声 MSE

令 $L_T=D_{\mathrm{KL}}(q(x_T\mid x_0)\|p(x_T))$，$L_0=-\log p_\theta(x_0\mid x_1)$，对 $t\ge2$：

$$
L_{t-1}=D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right). \tag{2.4}
$$

反向一步 $p_\theta(x_{t-1}\mid x_t)=\mathcal N(\mu_\theta(x_t,t),\beta_t I)$，真实后验也是对角高斯；两高斯 KL 化简后只剩均值差平方。把均值差用式 (2.3) 写成噪声形式，得到 DDPM 的简化目标：

$$
L_{\mathrm{simple}}(\theta)=\mathbb E_{t,x_0,\epsilon}\left\|\epsilon-\epsilon_\theta(x_t,t)\right\|^2,
\qquad t\sim\mathrm{Uniform}\{1,\dots,T\},\ \epsilon\sim\mathcal N(0,I). \tag{2.5}
$$

权重 $w_t$ 被丢掉是“重新加权”的代理目标，不是 ELBO 恒等变形。若换成 $x_0$ 预测（Ablation B），目标变为

$$
L_{x_0}(\theta)=\mathbb E_{t,x_0,\epsilon}\left\|x_0-\hat x_0(x_t,t)\right\|^2. \tag{2.6}
$$

**重要**：对固定的 $(x_t,t)$，$\epsilon$ 与 $x_0$ 一一对应，但均匀采样 $t$ 后，两种目标对各个 $t$ 的隐含权重不同；不同 schedule 下 $\bar\alpha_t$ 分布也变了。因此 **A 与 B 的 loss 数值不能同 E0 的 $L_{\mathrm{simple}}$ 横比**。

## 2.3 反向过程与采样

固定后验方差 $\sigma_t^2=\beta_t$，均值 $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\big)$。用 $\hat x_0$ 改写后（统一 `clip_denoised` 采样使用）：

$$
\mu_\theta=c_1x_t+c_2\,\hat x_0^{\mathrm{clip}},\quad
c_1=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},\quad
c_2=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t},\quad
\hat x_0^{\mathrm{clip}}=\mathrm{clip}(\hat x_0,-1,1). \tag{2.7}
$$

从 $x_T\sim\mathcal N(0,I)$ 起，$t=T,\dots,1$：

$$
x_{t-1}=\mu_\theta+\sqrt{\beta_t}\,z\ \ (t>1),\qquad x_0=\mu_\theta\ \ (t=1),\qquad z\sim\mathcal N(0,I). \tag{2.8}
$$

**为什么需要裁剪**：$t=1$ 时 $\bar\alpha_0=1$，式 (2.7) 自动给出 $c_1=0,c_2=1$，不需要除 $\sqrt{1-\bar\alpha_t}$；而 cosine 尾部 $\beta_T=0.999$、$\alpha_T=0.001$，如果沿用无约束的 ε 形式 $\mu=(x_t-\beta_t\hat\epsilon/\sqrt{1-\bar\alpha_t})/\sqrt{\alpha_t}$，会把 $\hat\epsilon$ 的小误差放大约 $1/\sqrt{\alpha_T}\approx31.6$ 倍。裁剪 $\hat x_0$ 限制漂移，是标准 DDPM `clip_denoised` 的数值稳定措施。

## 2.4 数学量 ↔ 消融项对照

| 数学对象 / 假设 | 对应代码 | 对应实验 |
|---|---|---|
| β schedule、$\bar\alpha_t$ | `src/diffusion.py` `linear_beta_schedule` / `cosine_beta_schedule` | Ablation A |
| $t\sim\mathrm{Uniform}\{1..T\}$、ε / $x_0$ 目标 | `GaussianDiffusion.training_loss` | Ablation B |
| EMA 权重 $\theta_{\mathrm{ema}}$ | `src/ema.py` `ModelEMA` | Ablation C |
| 网络容量（SmallUNet 宽度） | `src/model.py` `base_channels` | Ablation D |
| 后验均值 + $\sigma_t^2=\beta_t$ + 裁剪 | `src/sample.py` `sample_ddpm` | 所有采样 |

# 3 实验方法 {#sec-method .chapter}

::: {.keypoints}
**本节要点**

- 控制变量：同数据、同 seed、同数据顺序、同预算、同采样种子与采样器；每次只改一个配置项。
- 先最小验证再放大：schedule 单测 → 边界时间步形状 → 单 batch overfit → 短 smoke → 正式 2500 步。
- 指标分层：同目标 loss；配对 8×8 采样网格；参数量/训练耗时/训练显存/采样耗时/裁剪比例/样本统计；小预算不强行算 FID/KID。
:::

## 3.1 控制变量与实验口径

| 项目 | 固定设置 | 说明 |
|---|---|---|
| 数据 | MNIST 训练集 60000 张，28×28，归一化 $[-1,1]$ | 复用本地 idx，不重复下载；无数据增广 |
| 训练 | T=1000，batch=128，AdamW lr=2e-4，wd=1e-4，grad clip=1.0，2500 steps，seed=42 | DataLoader 用独立 seed=42 的 `torch.Generator` |
| 模型 | SmallUNet（base=32/48，time_dim=128，groups=8，离散时间嵌入 T=1000） | 两次下采样 28→14→7，再上采样回 28 |
| 采样 | DDPM 祖先采样，T=1000，$\sigma_t^2=\beta_t$，`clip_denoised` + x0 形式均值，n=64，seed=123 | 同一初始噪声 $\epsilon$；n=4 同 seed 再采两次验证确定性 |
| 不采用 | FID/KID、DDIM、条件生成、数据增广、学习率调度 | 2500 步小预算下 FID 噪声大，不适合作为主指标 |

**Ablation 配置核对**：各实验配置与 baseline 的 `diff -u` 只包含 experiment 名、输出目录与一个有效变量（A：`beta_schedule`+`cosine_s`；B：`prediction_type`；D：`model.base_channels`）；C 复用 baseline `ckpt_last.pt` 的 `model` / `ema` 两套权重。

## 3.2 指标定义

- **Loss**：每 25 步记录最近 25 步的平均训练 loss；`<=` 同目标、同 schedule 才可横比。
- **参数量 / 训练耗时 / 峰值显存**：训练脚本结束时统计；采样耗时单独计时（仅采样循环，不含加载模型与画图）。
- **$\hat x_0$ 裁剪比例**：采样全过程（T 步 × n × 28 × 28 元素）中被裁到 $\pm1$ 的元素占比，反映数值稳定压力。
- **样本 mean / std**：生成 64 张像素统计；参考 MNIST 训练集标准化后 mean=−0.7387、std=0.6162（仅作偏移参考，不是质量分数）。
- **确定性**：同 seed 采 2 次 n=4，最大绝对差必须为 0（本报告全部为 0.0）。

## 3.3 统一实验卡片模板

::: {.expcard}
### 实验卡片模板
| 字段 | 要回答的问题 |
|---|---|
| **Question** | 这次实验要回答什么问题？ |
| **Hypothesis** | 在跑之前，你预期看到什么现象？为什么？ |
| **Change** | 唯一改动是什么？对应哪个公式/超参？ |
| **Control** | 哪些条件被固定？（seed、数据顺序、步数、采样种子、采样器） |
| **Measure** | 看哪些指标 / 图？哪些不能比？ |
| **Result** | 只写实测数字与图，先不解释 |
| **Interpretation** | 现象说明了什么？有哪些替代解释/不确定性？ |
| **Transfer** | 这个方法/坑如何迁移到其他 DDPM 实验？ |
:::

## 3.4 四道验证门（本实验真实流程）

1. **Schedule 单测**：β 范围、$\bar\alpha_t$ 严格递减、$\bar\alpha_T$ 足够接近 0、`q_sample` 与闭式在 $x_0=0$ 时一致（`test_schedule.py`、`test_cosine_schedule.py`）。
2. **形状/边界测试**：$t=0,1,500,999$ 时模型输入输出均为 `[B,1,28,28]` 且有限，打印参数量（`test_shapes.py`）。
3. **目标/单元测试**：EMA 更新公式（`test_ema.py`）；x0/ε 目标选择正确（`test_x0_objective.py`）。
4. **单 batch overfit + 短 smoke**：128 张固定图反复训练 200 步验证 loss 明显下降（Phase 1）；正式训练前先跑 50 步验证 checkpoint 保存与重载。

# 4 Baseline E0：linear β + ε + EMA {#sec-baseline .chapter}

::: {.keypoints}
**本节要点**

- 配置：T=1000 linear β、ε 目标、SmallUNet base=32（1.053M 参数）、EMA 0.995、batch 128、lr 2e-4、2500 步、seed 42。
- 训练：interval loss 0.3833（step 25）→ 0.0277（step 2500），耗时 169.8 s，峰值显存 668.7 MB；checkpoint 重载通过。
- 采样：seed=123，64 张耗时 9.21 s；像素 mean/std = −0.5391/0.5239（比 MNIST 偏亮/噪声底高）；多数是可辨认数字，但灰色噪声块明显存在。
:::

::: {.expcard}
### 实验卡片 · Baseline E0 <span class="badge baseline">BASELINE</span>
| 字段 | 内容 |
|---|---|
| **Question** | 小预算教学型 DDPM 能否稳定训练并生成可辨认 MNIST 样本？作为所有单变量 ablation 的对照。 |
| **Hypothesis** | 2500 步应能把噪声 MSE 降到约 0.03 量级；采样应出现可辨认数字笔画，小预算下仍会有噪声/断裂样本。 |
| **Change** | 无（基准配置） |
| **Control** | seed=42；MNIST 28×28 $[-1,1]$；T=1000，β 线性 $10^{-4}\to0.02$；ε 目标；SmallUNet base=32、time_dim=128、groups=8；batch=128；AdamW lr=2e-4、wd=1e-4、clip=1.0；EMA 0.995；2500 steps。 |
| **Measure** | 参数量、interval loss、训练耗时、峰值显存、采样耗时、64 张同 seed 网格、样本统计、确定性检查。 |
| **Result** | 1,053,153 参数；loss 0.3833→0.0277（最低 0.0274，−92.8%）；训练 169.8 s（67.9 ms/step），峰显 668.7 MB；EMA-raw L2 差 1.753；重载通过；采样 9.21 s，裁剪比例 0.2012，mean/std −0.5391/0.5239。 |
| **Interpretation** | 训练链路稳定、loss 进入平台；但平台 ≠ 生成质量足够好；采样多数可辨认，仍有噪声块。baseline 是对照锚点，不做“质量好坏”最终判定。 |
| **Transfer** | 先做四道验证门，再确定 baseline 预算；固定采样种子/步数/采样器/权重作为所有 ablation 的公共对照。 |
:::

![图 4-1　Baseline 训练 loss 曲线（每 25 步区间平均；纵轴 0.05 网格）](/experiments/baseline_linear_eps_ema/loss_curve.svg)

| step | 25 | 250 | 500 | 1000 | 1500 | 2000 | 2500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| interval loss | 0.3833 | 0.0515 | 0.0402 | 0.0331 | 0.0295 | 0.0297 | 0.0277 |

![图 4-2　Baseline 采样网格（8×8，n=64，seed=123，EMA 权重；统一裁剪采样；白字黑底来自 $[-1,1]$ 归一化）](/experiments/baseline_linear_eps_ema/sample_grid.png)

**观察（先现象，后解释）**：在 2500 步、T=1000、约 1M 参数下，baseline 的训练 loss 在 1500 步后基本平台化（0.028–0.030）；采样网格中多数格子是数字笔画，但灰色噪声块（如第 1 行第 3/6 列、第 3 行第 3 列、第 4 行第 1–2 列、第 8 行第 2/6 列）说明模型在部分初始噪声样本上仍未能形成结构。样本 mean=−0.5391 高于真实 MNIST 的 −0.7387，提示背景偏亮/噪声底偏高（仅现象描述，不作为结论）。

# 5 Ablation A：β schedule linear → cosine {#sec-ablation-a .chapter}

::: {.keypoints}
**本节要点**

- 唯一改动：`beta_schedule: linear → cosine`（$s=0.008$，$\beta_t\le0.999$）；其余与 baseline 完全相同。
- 训练 loss 0.0467 高于 linear 的 0.0277，但**跨 schedule loss 不可直接比较**（时间权重不同）。
- 配对采样（seed=123）中 cosine 明显更干净：几乎所有格子是清晰数字，灰色噪声块显著减少；$\hat x_0$ 裁剪比例更低（0.1450 vs 0.2012）。
- 重要踩坑：cosine 尾部 $\beta_T=0.999$、$\alpha_T=0.001$，不裁剪的旧采样器直接爆炸出白色饱和块；统一 `clip_denoised` 后修复。
:::

::: {.expcard}
### 实验卡片 · Ablation A <span class="badge ablation">ABLATION</span>
| 字段 | 内容 |
|---|---|
| **Question** | 只把 β schedule 换成 cosine，训练与样本如何变化？ |
| **Hypothesis** | cosine 让 $\bar\alpha_t$ 在中段下降更快、末端平滑，SNR 曲线更合理；但小预算下收益不确定，且尾部 β 大，对采样数值稳定敏感。 |
| **Change** | `beta_schedule: linear → cosine`，`cosine_s=0.008`，β 截断 ≤0.999；配置 diff 另含 experiment/out_dir。 |
| **Control** | seed=42、MNIST、T=1000、ε 目标、base=32（1,053,153 参数）、batch=128、lr=2e-4、wd=1e-4、clip=1.0、EMA 0.995、2500 steps；采样 seed=123、n=64、统一裁剪采样。 |
| **Measure** | 参数量、interval loss、训练耗时/峰显、采样耗时、裁剪比例、配对网格、样本统计。 |
| **Result** | loss 0.4532→0.0467（min 0.0464）；训练 172.6 s（69.0 ms/step），峰显 668.7 MB；EMA-raw L2 差 1.171；重载通过；采样 9.28 s，裁剪比例 0.1450，mean/std −0.6096/0.5532。 |
| **Interpretation** | loss 更高不可解读为更差（跨 schedule 权重不同）；配对网格上 cosine 明显更干净、裁剪压力更低。单 seed 定性证据，需多 seed/FID 确认。 |
| **Transfer** | 跨 schedule 比较用配对样本/分布指标而非 loss；cosine 必须搭配稳定采样（`clip_denoised` 或等价数值保护）。 |
:::

**配置 diff（唯一有效变量）**

```diff
-  "experiment": "baseline_linear_eps_ema",
+  "experiment": "ablation_a_cosine",
-  "beta_schedule": "linear",
+  "beta_schedule": "cosine",
+  "cosine_s": 0.008,
-  "out_dir": "experiments/baseline_linear_eps_ema"
+  "out_dir": "experiments/ablation_a_cosine"
```

**schedule 数值检查**（`tests/test_cosine_schedule.py`）：$\beta_1=4.128\times10^{-5}$，$\beta_T=0.999$（1 个值被截断），$\bar\alpha_T=2.43\times10^{-9}$，$\bar\alpha_t$ 严格递减；linear 对照 $\bar\alpha_T=4.04\times10^{-5}$。

![图 5-1　Ablation A（cosine）训练 loss 曲线；注意与 baseline 的纵轴数值不可直接比较](/experiments/ablation_a_cosine/loss_curve.svg)

![图 5-2　同 seed=123、同 2500 步：linear（左）与 cosine（右）配对采样对照；两组均用统一 `clip_denoised` 采样](/experiments/ablation_a_cosine/compare_linear_vs_cosine.png)

**结果表**

| 指标 | Baseline（linear） | Ablation A（cosine） |
|---|---:|---:|
| 参数量 | 1,053,153 | 1,053,153 |
| 最终 interval loss（step 2500） | 0.0277 | 0.0467 |
| 训练耗时 / 峰值显存 | 169.8 s / 668.7 MB | 172.6 s / 668.7 MB |
| EMA-raw L2 差 | 1.753 | 1.171 |
| 采样耗时（n=64, T=1000） | 9.20 s | 9.28 s |
| $\hat x_0$ 裁剪比例 | 0.2012 | 0.1450 |
| 样本 mean / std | −0.5391 / 0.5239 | −0.6096 / 0.5532 |

**怎么解释**：配对网格中右图几乎每个格子都是结构完整的数字，灰色噪声块和破碎笔画远少于左图；样本 mean/std 也更靠近真实 MNIST（−0.7387/0.6162）。与此一致，cosine 的 $\hat x_0$ 裁剪比例更低（0.1450 vs 0.2012），说明学到的 $x_0$ 估计落在合法像素范围的比例更高。训练 loss 数值偏高并不矛盾：cosine 在低噪声段 $\beta_t$ 很小、早期大量时刻几乎无噪，均匀采样 $t$ 的平均 ε-MSE 尺度与 linear 不同。

::: {.callout .fail}
**踩坑：无约束采样的余弦爆炸**
首次直接套用旧的无约束 ε 形式采样（`--no-clip-denoised`），cosine 网格出现大片饱和白色块。原因：$\beta_T=0.999$、$\alpha_T=0.001$，均值公式除以 $\sqrt{\alpha_T}=0.0316$ 把预测误差放大 31 倍，同时 $\sqrt{\beta_T}\approx1$ 继续加噪，最后几步累积爆炸。改用式 (2.7) 的 $\hat x_0$ 裁剪 + x0 形式均值后，cosine 与 baseline 都稳定。
:::

# 6 Ablation B：预测目标 ε → x0 {#sec-ablation-b .chapter}

::: {.keypoints}
**本节要点**

- 唯一改动：`prediction_type: epsilon → x0`；训练用 $\|x_0-\hat x_0(x_t,t)\|^2$，采样把 $\hat x_0$ 裁到 $[-1,1]$。
- 训练 loss 0.1521 **不可**与 baseline 的 0.0277 横比（目标与时间权重不同）。
- 配对网格中 x0 组几乎每个格子都是清晰数字，噪声块极少；样本 mean/std = −0.7508/0.5987，非常接近 MNIST（−0.7387/0.6162）。
- 数值稳定：全过程 29.9% 的 $\hat x_0$ 元素被裁到边界（高于 baseline 的 20.1%），裁剪是 x0 参数化可用关键。
:::

::: {.expcard}
### 实验卡片 · Ablation B <span class="badge ablation">ABLATION</span>
| 字段 | 内容 |
|---|---|
| **Question** | 只把预测目标从 ε 换成 $x_0$，训练与样本如何变化？ |
| **Hypothesis** | 给定 $(x_t,t)$ 时 ε 与 $x_0$ 一一对应，但 MSE 的隐含时间权重不同；x0 目标可能更早形成清晰笔画，同时需要裁剪/数值稳定。 |
| **Change** | `prediction_type: epsilon → x0`；损失改为 $\|x_0-\hat x_0\|^2$；采样时裁剪 $\hat x_0\in[-1,1]$ 后用 x0 形式均值更新（其余统一）。 |
| **Control** | seed=42、MNIST、T=1000 linear β、ε→x0 以外相同；base=32（1,053,153 参数）、batch=128、lr=2e-4、EMA 0.995、2500 steps；采样 seed=123、n=64、T=1000、$\sigma_t^2=\beta_t$。 |
| **Measure** | 参数量、interval loss（仅自身趋势）、训练耗时/峰显、采样耗时、裁剪比例、配对网格、样本统计。 |
| **Result** | $x_0$ loss 0.3053→0.1521（min 0.1447，平台）；训练 173.8 s（69.5 ms/step），峰显 668.7 MB；EMA-raw L2 差 1.319；采样 9.83 s，裁剪比例 0.2991，mean/std −0.7508/0.5987。 |
| **Interpretation** | 样本质量在配对网格上显著更干净；裁剪比例较高说明 x0 预测需要数值稳定措施；x0 loss 不可与 ε loss 横比。单 seed 结论需多 seed/FID 验证。 |
| **Transfer** | 换预测目标不要比 loss 数值；比较配对样本与数值统计；x0 参数化必须记录并处理裁剪/边界。 |
:::

**配置 diff**

```diff
-  "experiment": "baseline_linear_eps_ema",
+  "experiment": "ablation_b_x0",
-  "prediction_type": "epsilon",
+  "prediction_type": "x0",
-  "out_dir": "experiments/baseline_linear_eps_ema"
+  "out_dir": "experiments/ablation_b_x0"
```

**单测**（`tests/test_x0_objective.py`）：零输出模型下，x0 目标 loss $=0.332907=\mathbb E[x_0^2]$，ε 目标 loss $=0.977148=\mathbb E[\epsilon^2]$，梯度有限。

![图 6-1　Ablation B（x0 目标）训练 loss 曲线；纵轴是 $x_0$ MSE，不能与图 4-1 的噪声 MSE 比较数值](/experiments/ablation_b_x0/loss_curve.svg)

![图 6-2　同 seed=123、同 2500 步：ε 预测（左）与 x0 预测（右）配对采样；两组统一使用 `clip_denoised`](/experiments/ablation_b_x0/compare_eps_vs_x0.png)

**结果表**

| 指标 | Baseline（ε） | Ablation B（x0） |
|---|---:|---:|
| 参数量 | 1,053,153 | 1,053,153 |
| 自身目标最终 interval loss | 0.0277（噪声 MSE） | 0.1521（$x_0$ MSE，不可横比） |
| 训练耗时 / 峰值显存 | 169.8 s / 668.7 MB | 173.8 s / 668.7 MB |
| EMA-raw L2 差 | 1.753 | 1.319 |
| 采样耗时（n=64, T=1000） | 9.20 s | 9.83 s |
| $\hat x_0$ 裁剪比例 | 0.2012 | 0.2991 |
| 样本 mean / std | −0.5391 / 0.5239 | −0.7508 / 0.5987 |

**怎么解释**：x0 预测在采样网格上几乎每个格子都形成了完整数字，mean/std 也几乎贴合真实 MNIST；一个合理猜测是 $x_0$ 目标在低噪声时刻权重相对更大、更直接约束像素重建，因而在小预算下更快学到清晰笔画。裁剪比例 0.2991 明显高于 baseline，说明如果没有 `clip_denoised`，x0 预测更容易在训练/采样边界外漂移；本实验的稳定结果依赖于这一显式数值保护。该机制解释与参数化优势仍需多 seed、更长训练和 FID/KID 验证。

# 7 Ablation C：EMA on vs off {#sec-ablation-c .chapter}

::: {.keypoints}
**本节要点**

- 不重训：同一 baseline checkpoint（step 2500）分别用 EMA 权重与 raw 权重采样，seed=123、n=64、T=1000 相同。
- 结果与“EMA 更平滑”的直觉相反：**raw 权重网格明显更干净**，灰色噪声块更少；样本 mean/std 更接近 MNIST。
- 可能原因：decay=0.995 的有效窗口约 $1/(1-\lambda)=200$ 步；2500 步时模型仍在快速变化，EMA 仍带随机初始化滞后；EMA-raw L2 差 1.753。
- 仅单 checkpoint 观察，不推广为“EMA 永远差”；小预算下 EMA 不是免费提升。
:::

::: {.expcard}
### 实验卡片 · Ablation C <span class="badge ablation">ABLATION</span>
| 字段 | 内容 |
|---|---|
| **Question** | 同一训练结果上，采样使用 EMA 权重 vs raw 训练权重是否有差别？ |
| **Hypothesis** | EMA 平滑优化轨迹，预期样本更干净；但小预算下差别可能很小。 |
| **Change** | 采样权重 `ema` → `model`（EMA on → off） |
| **Control** | 同一 baseline `ckpt_last.pt`（step 2500）；模型/T=1000 linear β/seed=123/n=64/统一裁剪采样完全相同；不重新训练。 |
| **Measure** | 配对网格、采样耗时、$\hat x_0$ 裁剪比例、样本 mean/std、EMA-raw L2 差。 |
| **Result** | EMA on：9.21 s，裁剪 0.2012，mean/std −0.5391/0.5239；EMA off：9.28 s，裁剪 0.3089，mean/std −0.6737/0.5848；EMA-raw L2 差 1.753。 |
| **Interpretation** | 与预期相反：raw 网格更干净、统计更接近 MNIST；在 2500 步/decay .995 下 EMA 可能滞后于仍在变化的权重。单 checkpoint/单 seed 定性结论。 |
| **Transfer** | EMA on/off 用同一 checkpoint 两套权重即可，无需重训；报告 EMA decay、有效窗口与总步数；多 checkpoint 验证 EMA 收益随训练的变化。 |
:::

![图 7-1　同一 baseline checkpoint（step 2500）的采样对照：EMA on（左，EMA 权重）vs EMA off（右，raw 权重），同 seed=123](/experiments/ablation_c_ema_off/compare_ema_on_vs_off.png)

| 指标 | EMA on（采样 `ema`） | EMA off（采样 `model`） |
|---|---:|---:|
| 采样耗时（n=64, T=1000） | 9.21 s | 9.28 s |
| 采样峰值显存 | 88.8 MB | 88.8 MB |
| $\hat x_0$ 裁剪比例 | 0.2012 | 0.3089 |
| 样本 mean / std | −0.5391 / 0.5239 | −0.6737 / 0.5848 |
| 参考 MNIST mean / std | −0.7387 / 0.6162 | −0.7387 / 0.6162 |

**怎么解释**：这是本次实验最有价值的“反直觉/阴性结果”之一。EMA 的滑动平均公式 $\theta_{\mathrm{ema}}\leftarrow0.995\theta_{\mathrm{ema}}+0.005\theta$ 从随机初始化开始，有效记忆约 200 步；在 2500 步的小预算里，模型 loss 在 1000–1500 步后仍在缓慢变化，EMA 仍显著带着早期权重滞后（L2 差 1.753），因此采样时反而不如当前 raw 权重。迁移到更长训练（例如 > 10 个有效窗口、学习率已衰减）时 EMA 往往更有益，因此报告 EMA 实验必须同时报告 decay 与训练步数。

# 8 Ablation D：UNet 宽度 32 → 48 {#sec-ablation-d .chapter}

::: {.keypoints}
**本节要点**

- 唯一改动：`model.base_channels: 32 → 48`；其余同 baseline。参数量 1.053M → 2.109M（2.00×）。
- 训练：loss 0.0277 → 0.0259（小幅），耗时 169.8 → 254.1 s（1.50×），峰值显存 668.7 → 999.2 MB。
- 采样：9.20 → 15.13 s（1.64×）；配对网格上 width 48 多数笔画更完整、灰色噪声块更少。
- 结论：同预算下加宽带来可见的样本改善，但成本明显上升；收益有限，需多 seed 验证。
:::

::: {.expcard}
### 实验卡片 · Ablation D <span class="badge ablation">ABLATION</span>
| 字段 | 内容 |
|---|---|
| **Question** | 同数据、同步数、同采样协议下，把 SmallUNet 加宽是否改善采样质量？代价多大？ |
| **Hypothesis** | 更宽通道提升模型容量，理论上降低 loss 并让笔画更完整；但小预算下收益可能有限，耗时明显上升。 |
| **Change** | `model.base_channels: 32 → 48`（其余配置与 baseline 完全一致） |
| **Control** | seed=42、MNIST、T=1000 linear β、ε 目标、batch=128、lr=2e-4、EMA 0.995、2500 steps；采样 seed=123、n=64、统一裁剪采样。 |
| **Measure** | 参数量、interval loss、训练耗时/峰显、采样耗时、裁剪比例、配对网格、样本统计。 |
| **Result** | 参数 2,109,009（2.109M，2.00×）；loss 0.3016（step25）→0.0259（step2500，min 0.0256）；训练 254.1 s（101.7 ms/step，1.50×），峰显 999.2 MB；采样 15.13 s（1.64×），裁剪 0.2064，mean/std −0.6347/0.5398。 |
| **Interpretation** | loss 小幅下降但参数×2、采样×1.64；配对网格上多数笔画更完整、噪声块更少（单 seed 定性）。 |
| **Transfer** | 宽度是容量单变量旋钮；小显存/小预算下 width32 更划算；若加宽，同时报告参数、时间、显存与配对样本，并用多 seed/FID 验证。 |
:::

**配置 diff（唯一有效变量）**

```diff
-  "experiment": "baseline_linear_eps_ema",
+  "experiment": "ablation_d_width48",
-    "base_channels": 32,
+    "base_channels": 48,
-  "out_dir": "experiments/baseline_linear_eps_ema"
+  "out_dir": "experiments/ablation_d_width48"
```

![图 8-1　Ablation D（width 48）训练 loss 曲线](/experiments/ablation_d_width48/loss_curve.svg)

![图 8-2　同 seed=123、同 2500 步、同裁剪采样协议：Baseline width 32（左）vs Ablation D width 48（右）](/experiments/ablation_d_width48/compare_width32_vs_width48.png)

| 指标 | Baseline（width 32） | Ablation D（width 48） | 变化 |
|---|---:|---:|---:|
| 参数量 | 1,053,153 | 2,109,009 | 2.00× |
| 最终 interval loss（step 2500） | 0.0277 | 0.0259 | −6.5% |
| 训练耗时 / 峰值显存 | 169.8 s / 668.7 MB | 254.1 s / 999.2 MB | 1.50× / +330.5 MB |
| 采样耗时（n=64, T=1000） | 9.20 s | 15.13 s | 1.64× |
| EMA-raw L2 差 | 1.753 | 1.943 | — |
| 样本 mean / std | −0.5391 / 0.5239 | −0.6347 / 0.5398 | — |

**怎么解释**：配对网格上右图多数格子的笔画更连续、噪声块更少（例如 baseline 第 1 行第 3/6 列、第 3 行第 3 列、第 4 行第 1–2 列等噪声样本，在 width 48 对应位置变成更清楚的数字），说明更大容量在小预算下也带来了可见收益；但最终 loss 仅下降约 0.0018（6.5%），而参数量翻倍、采样时间增加 64%，性价比并不高。合理折中是保留 width 32 作为 baseline，在需要更高样本质量且算力允许时再选 width 48。

# 9 失败实验与踩坑记录 {#sec-failures .chapter}

::: {.keypoints}
**本节要点**

- 保留所有失败与修复：前向调用 bug、cosine 采样爆炸、对照图标签超出画布、GitHub 连接器只读/凭据问题。
- 阴性/反直觉结果同样保留：小预算下 EMA off 反而比 EMA on 干净（§7）；loss 降幅小不代表样本无差异（§8）。
- 每次失败都按“错误现象 → 根因 → 最小修复 → 复测”记录，不静默跳过。
:::

| # | 现象 | 根因 | 修复 / 结果 |
|---|---|---|---|
| 1 | `test_shapes` 报 `TypeError: forward() takes 2 positional arguments but 3 were given` | 下采样块 `d1/d2` 用 `nn.Sequential`，无法把时间嵌入 `temb` 传给每个 `ResBlock` | 改为 `ResSeq(nn.Module)` 循环传 `temb`；不改公式/超参，测试通过 |
| 2 | cosine 首次采样出现大片饱和白块/噪声（图见 §5） | cosine 尾部 $\beta_T=0.999,\alpha_T=0.001$；无约束 ε 形式均值除以 $\sqrt{\alpha_T}=0.0316$ 放大误差约 31×，且 $\sqrt{\beta_T}\approx1$ 继续加噪 | 统一 `clip_denoised`：每步裁 $\hat x_0\in[-1,1]$ + x0 形式均值（式 2.7）；保留 `--no-clip-denoised` 复现失败；重采 baseline/A/C/D 后正常 |
| 3 | 对照图右侧标签超出画布 | 标签文本宽于 520px 列宽 | `make_comparison_sheet.py` 增加自动缩字号（21→14）；重生成对照图 |
| 4 | GitHub 连接器创建仓库/写文件 403；本机 `git push` 无凭据 | 连接器只读；GCM 未登录 | 用户创建空仓库后，通过 `git credential-manager github login --browser --username taiyi021` 浏览器授权；成功 push 到 `exp/ddpm-learning` |
| 5 | 小预算下 EMA off（raw 权重）比 EMA on 更干净 | 可能：decay=0.995 有效窗口约 200 步，2500 步内 EMA 仍显著滞后于快速改善的 raw 权重（L2 1.753） | 作为阴性/反直觉结果保留（§7）；不推广为“EMA 永远差”，后续应做多 checkpoint 对照 |
| 6 | x0 参数化 vs ε 参数的 loss 数值差异大 | 目标不同 + 时间权重不同，不可横比 | 在 §6 与卡片明确标注不可比；改用配对采样与统计比较；记录裁剪比例 |
| 7 | 单 batch overfit 仅证明链路，不代表泛化 | 固定 128 张反复训练 200 步 | 仅作 Phase 1 门禁；生成质量看正式训练后的未参与样本网格与多种子 |

::: {.callout .fail}
**关于“失败实验”的态度**：第 5 条不是代码失败而是**假设未得到支持**；第 2 条是数值稳定性失败并被修复；两类都写进报告，写清证据与替代解释，比只展示“好看的结果”更有学习价值。
:::

# 10 可迁移的 DDPM 实验 Checklist {#sec-checklist .chapter}

::: {.keypoints}
**本节要点**

- 把一个实验从“跑通”提升到“可复现、可解释、可迁移”的检查清单。
- 每次新增 ablation 前复制此清单；报告/PDF 中保留真实结果，不补造未跑过的项。
:::

| 阶段 | 检查项 |
|---|---|
| **A. 问题与假设** | □ 先写 Question / Hypothesis，再写代码与跑实验<br>□ 明确要改变的唯一变量，以及对应的 DDPM 公式/假设<br>□ 预先写下“什么结果会支持/反驳假设” |
| **B. 数据与预算** | □ 数据来源、分辨率、标准化范围、是否增广、是否 pad<br>□ 设备与预算：T、steps、batch、lr、EMA、seed 写进 config<br>□ 小预算先声明，不用长训练伪装结论 |
| **C. 代码正确性门禁** | □ schedule 单测：β 范围、$\bar\alpha_t$ 单调、$\bar\alpha_T\approx0$、`q_sample` 闭式一致<br>□ 形状/边界：$t=0,1,T/2,T-1$、输出有限、参数量打印<br>□ 单 batch overfit：固定 batch 200 步 loss 明显下降<br>□ 新目标/新 schedule 先跑 50 步 smoke + checkpoint 保存重载 |
| **D. 训练与 checkpoint** | □ seed、DataLoader generator、cuDNN deterministic 设置<br>□ 记录 interval loss、耗时、峰值显存、EMA 更新数<br>□ checkpoint 保存 model + EMA + config + step；加载后独立模型重载并边界前向 |
| **E. 采样与评估** | □ 固定采样器（DDPM ancestral）、T、$\sigma_t^2$ 约定、`clip_denoised` 策略<br>□ 固定初始噪声 seed 与 n（本报告 n=64、seed=123）；同 seed n=4 重采两次验证确定性<br>□ 每步记录 $\hat x_0$ 裁剪比例等数值指标<br>□ 保存原始网格与配对对照图，不只放最好看的图<br>□ 小预算不硬算 FID/KID；若算，声明样本数、特征网络与不确定性 |
| **F. 比较与解释** | □ 配对比较：同 seed、同预算、同 checkpoint、同采样协议<br>□ 不同目标/不同 schedule 不比 loss 数值；看样本、数值统计与分布指标<br>□ 单一变量、同 diff 检查：配置 diff 只含变量与路径<br>□ 阴性/反直觉结果保留并记录可能解释 |
| **G. 复现与归档** | □ 一键脚本、config、环境版本、命令、commit hash、产物目录<br>□ 每个 ablation 单独 commit；不直接 push main<br>□ 实验卡片 + `experiment_log.md` 追加记录（错误信息/根因/修复/复测） |
| **H. 报告写作** | □ 每节“本节要点”+ 卡片 + 配对图 + 结果表<br>□ 公式带编号、图带 caption、表格不超页、代码块可换行<br>□ PDF 校验：页数、书签、链接、溢出、空白页、样张抽查 |

# 11 理解检查题与参考答案 {#sec-questions .chapter}

::: {.keypoints}
**本节要点**

- 先合上报告独立作答，再对照答案（答案在本节后半）。
- 题目覆盖：前向闭式、loss 不可横比、cosine 爆炸原因、x0 裁剪、EMA 滞后、加宽实验的性价比、单 batch overfit 的边界、配对采样协议。
:::

::: {.box .check}
**问题**

- **Q1** 写出 $q(x_t\mid x_0)$ 的闭式，并说明从单步 $q(x_t\mid x_{t-1})$ 推闭式时用到了哪两条性质。
- **Q2** 为什么 cosine 与 linear 的训练 loss 数值不能直接比较高低？本实验中两者结束值分别是多少？
- **Q3** cosine 采样为什么在旧的无约束 ε 形式下会爆炸？`clip_denoised` 的稳定机制是什么？
- **Q4** 为什么 ε 与 x0 两种预测目标不能直接比较 loss 数值？本实验中各自的裁剪比例大约是多少？
- **Q5** 小预算下发 EMA off 反而比 EMA on 干净，最合理的解释是什么？还需要怎样补证据才能下更强结论？
- **Q6** 加宽模型实验（width 32→48）中，参数量、训练时间、采样时间和 loss 分别变化了多少？你会怎样向别人建议是否采用 width 48？
- **Q7** 单 batch overfit 200 步能把 loss 降到 0.055，这能证明/不能证明什么？
- **Q8** 为什么所有 ablation 必须用同一初始噪声种子 seed=123 并报告 n=64？如果改 seed 可能看到什么？
:::

## 参考答案

- **A1** $q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$，采样式 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$。用到：**重参数化**把高斯采样写成线性变换；**独立高斯相加**时均值相加、方差相加（协方差为 0），递推合并所有步。
- **A2** 两种 schedule 下 $\bar\alpha_t$ 分布不同，$t$ 均匀采样时 ε-MSE 对噪声水平的隐含权重改变，平均 loss 数值不是同一量纲的“质量分数”。本实验 cosine 结束 interval loss = **0.0467**，linear baseline = **0.0277**，但配对采样上 cosine 明显更干净。
- **A3** cosine 的 $\beta_T=0.999$、$\alpha_T=0.001$，无约束 ε 均值公式 $\mu=(x_t-\beta_t\hat\epsilon/\sqrt{1-\bar\alpha_t})/\sqrt{\alpha_t}$ 中 $1/\sqrt{\alpha_T}\approx31.6$ 把 $\hat\epsilon$ 的小误差放大；同时 $\sqrt{\beta_T}\approx1$ 继续注噪，误差在最后几步累积放大。`clip_denoised` 每步把 $\hat x_0$ 限制在 $[-1,1]$，用 $x_0$ 形式后验均值 $\mu=c_1x_t+c_2\hat x_0$，系数有界（$t=1$ 时 $c_1=0,c_2=1$），阻止漂移爆炸。
- **A4** 对固定 $(x_t,t)$，ε 与 $x_0$ 一一对应，但 $t$ 均匀采样后两种 MSE 对各个 $t$ 的隐含权重不同（x0 目标在低噪声时刻权重相对更大），所以 loss 数值不可比。本实验全过程 $\hat x_0$ 裁剪比例：ε baseline ≈ **0.2012**，x0 ≈ **0.2991**。
- **A5** decay=0.995 的 EMA 有效窗口约 $1/(1-\lambda)=200$ 步；在 2500 步训练里，模型 loss 仍在缓慢变化，EMA 仍带有随机初始化滞后（EMA-raw L2 差 1.753），因此采样时 raw 权重更接近当前更优的模型。补强证据需要：多个 checkpoint（如 500/1500/2500/4000 步）+ 多 seed + 配对采样 + FID/KID 或人工盲评。
- **A6** 参数量 1,053,153 → 2,109,009（**2.00×**）；训练耗时 169.8 → 254.1 s（**1.50×**）；采样耗时 9.20 → 15.13 s（**1.64×**）；最终 loss 0.0277 → 0.0259（**−6.5%**）；峰值训练显存 668.7 → 999.2 MB。建议：如果算力/显存紧张，保持 width 32；若笔画完整性是主要问题且资源允许，再加宽，并用多种子/FID 验证收益是否稳定。
- **A7** 能证明：`q_sample`、网络前向/反向、loss、优化器链路正确且模型能记住固定 128 张图（loss 从 0.3849 降到 0.0550）。不能证明：泛化能力、未见过数据上的去噪效果、样本质量或 schedule/目标优劣。
- **A8** 固定初始噪声可以形成**配对比较**：不同模型/改动在相同起点噪声下采样，差异更可归因于改动本身而不是随机噪声；n=64 提供 8×8 网格供目视与统计。若换 seed，个别样本可能显著变好或变差（尤其噪声样本比例、裁剪比例会波动），单 seed 结论不能外推，需多 seed 重复或报告多种子统计。

# 12 复现命令、目录结构与 commit 列表 {#sec-repro .chapter}

::: {.keypoints}
**本节要点**

- 环境：`D:\conda_envs\pytorch\python.exe`（Python 3.9.25，torch 2.8.0+cu128，CUDA 可用，RTX 3060 Laptop 6GB）。
- 所有训练/采样/报告脚本均可一键重跑；数据复用 `ddpm_handbook/data/MNIST`，不联网下载。
- 代码仓库：<https://github.com/taiyi021/ddpm-learning-lab>，工作分支 `exp/ddpm-learning`；`main` 仅初始脚手架。
:::

## 复现命令

```bash
cd D:/迅雷下载/2026-12-14-00-42-00/ddpm-learning-lab

# Phase 1：最小训练链（约 10 秒）
PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase1.sh

# Phase 2：baseline 2500 步训练 + EMA（约 3 分钟）
PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase2.sh

# Phase 3：baseline 采样（seed=123, n=64；约 9 秒）
PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase3.sh

# Ablation A / B / D：训练 + 采样（各约 3–4 分钟；D 更慢）
"$PY" src/train.py --config configs/ablation_a_cosine.json
"$PY" src/sample.py --ckpt experiments/ablation_a_cosine/ckpt_last.pt --seed 123 --n 64
"$PY" src/train.py --config configs/ablation_b_x0.json
"$PY" src/sample.py --ckpt experiments/ablation_b_x0/ckpt_last.pt --seed 123 --n 64
"$PY" src/train.py --config configs/ablation_d_width48.json
"$PY" src/sample.py --ckpt experiments/ablation_d_width48/ckpt_last.pt --seed 123 --n 64

# Ablation C：同一 baseline checkpoint 用 raw 权重采样
"$PY" src/sample.py --ckpt experiments/baseline_linear_eps_ema/ckpt_last.pt \
  --seed 123 --n 64 --weights model --out-dir experiments/ablation_c_ema_off

# 汇总结果 + 重建本 PDF（Paged.js + Edge）
"$PY" scripts/collect_results.py
PYTHON="$PY" bash report/build_report.sh
```

## 目录结构

```text
ddpm-learning-lab/
├── README.md
├── experiment_log.md              # Phase/ablation 逐条日志
├── configs/
│   ├── phase1_smoke.json
│   ├── baseline_linear_eps_ema.json
│   ├── ablation_a_cosine.json
│   ├── ablation_b_x0.json
│   └── ablation_d_width48.json
├── src/
│   ├── utils.py  diffusion.py  model.py  ema.py  sample.py  train.py
├── tests/
│   ├── test_schedule.py  test_shapes.py
│   ├── test_overfit_one_batch.py  test_ema.py
│   ├── test_cosine_schedule.py  test_x0_objective.py
├── experiments/
│   ├── phase1_smoke/
│   ├── baseline_linear_eps_ema/   # ckpt, loss, sample, card
│   ├── ablation_a_cosine/
│   ├── ablation_b_x0/
│   ├── ablation_c_ema_off/
│   └── ablation_d_width48/
├── report/
│   ├── report.md  style.css  build.py  render_pdf.js  verify_pdf.py
│   ├── ddpm_learning_report.pdf
│   └── vendor/paged.polyfill.min.js
└── scripts/
    ├── run_phase1.sh  run_phase2.sh  run_phase3.sh
    ├── make_loss_curve.py  make_comparison_sheet.py  collect_results.py
```

## Commit 列表（`exp/ddpm-learning` 分支）

| Commit | 说明 |
|---|---|
| [`9d676b9`](https://github.com/taiyi021/ddpm-learning-lab/commit/9d676b9) | chore: 初始化仓库脚手架（main 与 exp 分支起点） |
| [`e75bab5`](https://github.com/taiyi021/ddpm-learning-lab/commit/e75bab5) | docs: 记录仓库设置与推送状态 |
| [`2b652ca`](https://github.com/taiyi021/ddpm-learning-lab/commit/2b652ca) | feat: 最小 DDPM 组件与单 batch overfit 测试（Phase 1） |
| [`d20c140`](https://github.com/taiyi021/ddpm-learning-lab/commit/d20c140) | feat: baseline 训练循环 + EMA + checkpoint（Phase 2） |
| [`1e5a755`](https://github.com/taiyi021/ddpm-learning-lab/commit/1e5a755) | feat: DDPM 祖先采样与 baseline 网格（Phase 3） |
| [`f53c480`](https://github.com/taiyi021/ddpm-learning-lab/commit/f53c480) | exp(ablation-d): 加宽 UNet 32→48 与配对采样 |
| [`5622af7`](https://github.com/taiyi021/ddpm-learning-lab/commit/5622af7) | exp(ablation-a): cosine schedule + 稳定裁剪采样；重采 baseline/C/D |
| [`4e5d3a1`](https://github.com/taiyi021/ddpm-learning-lab/commit/4e5d3a1) | exp(ablation-b): 预测目标 ε→x0 + 裁剪采样 |

> 本 PDF 与报告源文件在 `4e5d3a1` 之后的 report commit 中；`main` 分支停留在 `9d676b9`，实验代码不直接 push main。

# 附录 A 关键代码 diff {#sec-appendix-a .chapter}

## A.1 Cosine β schedule（Ablation A）

```python
def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
    alphas_cumprod_full = f / f[0]
    betas = 1.0 - (alphas_cumprod_full[1:] / alphas_cumprod_full[:-1])
    return betas.clamp(0.0, 0.999).to(torch.float32)
```

## A.2 预测目标切换（Ablation B）

```diff
-        pred = model(xt, t_idx)
-        return F.mse_loss(pred, noise)
+        pred = model(xt, t_idx)
+        target = noise if self.prediction_type == "epsilon" else x0
+        return F.mse_loss(pred, target)
```

## A.3 稳定后验均值采样（统一 `clip_denoised`）

```python
out = model(x, t_idx)
if pred_type == "epsilon":
    x0_pred = (x - torch.sqrt(1 - ab_t) * out) / torch.sqrt(ab_t)
else:
    x0_pred = out
if clip_denoised:
    clipped += int(((x0_pred < -1) | (x0_pred > 1)).sum().item())
    x0 = x0_pred.clamp(-1.0, 1.0)
ab_prev = abar[t - 2] if t > 1 else torch.ones((), device=dev)
beta_t = betas[t - 1]
c1 = torch.sqrt(alphas[t - 1]) * (1 - ab_prev) / (1 - ab_t)
c2 = torch.sqrt(ab_prev) * beta_t / (1 - ab_t)
mean = c1 * x + c2 * x0
if t > 1:
    x = mean + torch.sqrt(beta_t) * torch.randn(x.shape, device=dev, generator=gen)
else:
    x = mean
```

## A.4 EMA 更新（Ablation C）

```python
class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p, alpha=1.0 - self.decay)
```

# 附录 B 超参数总表 {#sec-appendix-b .chapter}

| 配置项 | Baseline | Ablation A | Ablation B | Ablation C | Ablation D |
|---|---|---|---|---|---|
| 数据 | MNIST 28×28 | 同左 | 同左 | 同左（同 ckpt） | 同左 |
| 训练 seed | 42 | 42 | 42 | —（不重训） | 42 |
| T | 1000 | 1000 | 1000 | 1000 | 1000 |
| β schedule | linear $10^{-4}\to0.02$ | cosine $s=0.008$, ≤0.999 | linear | linear | linear |
| 预测目标 | ε | ε | x0 | ε | ε |
| UNet base_channels | 32 | 32 | 32 | 32 | 48 |
| time_emb_dim / groups | 128 / 8 | 128 / 8 | 128 / 8 | 128 / 8 | 128 / 8 |
| 参数量 | 1,053,153 | 1,053,153 | 1,053,153 | 1,053,153 | 2,109,009 |
| batch / lr / wd | 128 / 2e-4 / 1e-4 | 同左 | 同左 | — | 同左 |
| grad clip | 1.0 | 1.0 | 1.0 | — | 1.0 |
| EMA decay | 0.995 | 0.995 | 0.995 | on/off 对照 | 0.995 |
| steps / log / ckpt | 2500 / 25 / 500 | 同左 | 同左 | — | 同左 |
| 采样 seed / n / T | 123 / 64 / 1000 | 同左 | 同左 | 同左 | 同左 |
| 采样器 / 后验方差 | DDPM / $\beta_t$ | 同左 | 同左 | 同左 | 同左 |
| 数值稳定 | `clip_denoised` + x0 形式均值 | 同左（必需） | 同左（裁剪预测 $x_0$） | 同左 | 同左 |

# 附录 C 术语表 {#sec-appendix-c .chapter}

| 术语 | 解释 |
|---|---|
| DDPM | Denoising Diffusion Probabilistic Models；固定前向加噪链 + 学习反向去噪高斯链的生成模型 |
| Forward / $q(x_t\mid x_{t-1})$ | 固定前向单步：向图像加入方差 $\beta_t$ 的高斯噪声 |
| 闭式 / $q(x_t\mid x_0)$ | 任意步 $t$ 的边缘分布，由重参数化与独立高斯相加推得 |
| $\alpha_t,\ \bar\alpha_t,\ \beta_t$ | $\alpha_t=1-\beta_t$；$\bar\alpha_t=\prod_{s\le t}\alpha_s$ 累计信号比例；$\beta_t$ 是每步噪声方差（噪声系数 $\sqrt{\beta_t}$ 才是标准差） |
| $L_{\mathrm{simple}}$ | 简化训练目标 $\mathbb E\|\epsilon-\epsilon_\theta(x_t,t)\|^2$；来自 ELBO 中高斯 KL 化简，丢掉时间权重 |
| ε 预测 / x0 预测 | 网络输出去噪噪声 ε 或直接输出干净图 $x_0$；两者可通过式 (2.3) 互换，但 loss 权重不同 |
| 后验 $q(x_{t-1}\mid x_t,x_0)$ | 给定 $x_0$ 时反向一步的真实高斯条件分布；反向网络 $p_\theta$ 用高斯近似它 |
| EMA | 模型权重的指数滑动平均，decay=0.995 对应有效窗口约 200 步；本实验用于采样对照 |
| 祖先采样 | 按 $t=T\to1$ 逐步从 $p_\theta(x_{t-1}\mid x_t)$ 采样；$\sigma_t^2=\beta_t$，$t=1$ 不加噪声 |
| `clip_denoised` | 每步将预测 $\hat x_0$ 裁剪到 $[-1,1]$ 再计算后验均值，防止数值爆炸/饱和 |
| Ablation | 单变量消融：只改一个因素、其余条件固定，看因果影响 |
| 配对采样 | 不同模型使用同一初始噪声种子（本报告 seed=123）与同一采样步数，减少随机差异、便于目视对照 |
| 失败实验 / 阴性结果 | 代码失败（错误/爆炸）或假设未获支持（如本报告小预算 EMA off 更干净）；都应保留并记录 |
| 可迁移 Checklist | 从一次实验提炼的检查项（§10），用于后续 DDPM 实验复用 |
