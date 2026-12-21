# Day 4 口试追问清单（DDPM）

> 用法：先遮住「答」，每题用 20–30 秒口述；答不上来的标记后回到 `day4_minimal.py` 对应行。
> 目标对齐：**能分别写训练与采样循环，解释前向加噪、噪声预测与反向生成**。

## A. 前向加噪（Forward）

**A1. 前向过程在干什么？为什么写成 $x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon$？**
答：逐步加入小高斯噪声，$T$ 步后接近 $\mathcal N(0,I)$。$\alpha_t=1-\beta_t$。乘 $\sqrt{\alpha_t}$ 是为了保持方差：若 $\mathrm{Var}(x_{t-1})=1$，则 $\mathrm{Var}(x_t)=\alpha_t\cdot1+\beta_t=1$；$\sqrt{\beta_t}$ 是标准差，方差才是 $\beta_t$。若不缩放直接加，方差会一路累加到 $T\beta$ 而不是 1。

**A2. 闭式 $q(x_t\mid x_0)$ 怎么推来的？**
答：$x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_{t-1}$，展开两步并用「独立高斯相加：均值相加、方差相加」：$x_t=\sqrt{\alpha_t\alpha_{t-1}}x_{t-2}+\sqrt{\alpha_t(1-\alpha_{t-1})+\beta_t}\,\epsilon'=\sqrt{\alpha_t\alpha_{t-1}}x_{t-2}+\sqrt{1-\alpha_t\alpha_{t-1}}\,\epsilon'$。归纳得 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$，其中 $\bar\alpha_t=\prod_{s=1}^t\alpha_s$。

**A3. $\bar\alpha_t$ 的物理意义？训练为什么能「任意 $t$ 一步加噪」？**
答：$\bar\alpha_t$ 是累计保留的信号比例，$\sqrt{\bar\alpha_t}$ 是信号系数，$\sqrt{1-\bar\alpha_t}$ 是噪声系数。有了闭式，训练时采到 $t$ 就直接用 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$ 一步生成 $x_t$，不必真跑 $t$ 次循环。（linear schedule 下 $\bar\alpha_{1000}\approx4\times10^{-5}$，$\sqrt{\bar\alpha_{1000}}\approx0.006$。）

**A4. 采样起点为什么直接取 $x_T\sim\mathcal N(0,I)$？**
答：$T$ 足够大且 schedule 让 $\bar\alpha_T\approx0$ 时，$q(x_T\mid x_0)$ 近似 $\mathcal N(0,I)$（严格说是带极小信号的混合高斯，实际差异可忽略）。所以从标准正态采样作为反向起点是合理近似。

## B. 噪声预测（Noise prediction）

**B1. 训练 loss 为什么是 $\|\epsilon-\epsilon_\theta(x_t,t)\|^2$？**
答：从 $\log p_\theta(x_0)$ 的 ELBO 出发，每步是 $D_{\mathrm{KL}}(q(x_{t-1}\mid x_t,x_0)\|p_\theta(x_{t-1}\mid x_t))$；两个高斯方差同取 $\beta_t$（或 $\tilde\beta_t$）时 KL 只剩均值差平方 $\|\tilde\mu_t-\mu_\theta\|^2/(2\beta_t)$。把真实后验均值 $\tilde\mu_t$ 与模型均值 $\mu_\theta$ 都写成「$x_t$ 减去某个噪声」的形式，均值差 $=\text{系数}\times(\epsilon-\epsilon_\theta)$，于是 $L_{t-1}=C_t+w_t\|\epsilon-\epsilon_\theta\|^2$。丢掉只依赖 $t$ 的权重 $w_t$ 就是 $L_{\mathrm{simple}}$（重新加权，不是恒等变形）。

**B2. 为什么预测噪声 $\epsilon$，不直接预测 $x_0$？**
答：两者可互推：$\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta)/\sqrt{\bar\alpha_t}$，$\epsilon=(x_t-\sqrt{\bar\alpha_t}x_0)/\sqrt{1-\bar\alpha_t}$。看网络输入的 $x_t$ 时，噪声在所有 $t$ 上近似 $\mathcal N(0,I)$，目标尺度稳定、好学；而 $x_0$ 在 $t$ 大时几乎被噪声淹没，直接回归很难。DDPM 论文用 $\epsilon$ 参数化 + 简单 MSE 效果最好；$x_0$ 参数化可用，但要注意裁剪，且 loss 数值与 $\epsilon$ 目标不可横比。

**B3. 为什么网络输入必须带时间步 $t$？去掉 $t$ 会怎样？**
答：同一个 $x_t$ 可以是「轻噪的干净图」也可以是「重噪的接近纯噪声」，该去掉多少噪声取决于 $t$。没有 $t$，网络只能给所有噪声水平一个平均预测，去掉噪强度不对，训练和采样都会变差。

**B4. 网络输入输出分别是什么形状？它学方差吗？**
答：输入 $x_t$ 与 $t$，输出与 $x_t$ 同形状的噪声预测（灰度 1×28×28）；DDPM 不学方差，采样方差直接设 $\sigma_t^2=\beta_t$ 或 $\tilde\beta_t$（本实验统一取 $\beta_t$）。

## C. 反向生成（Reverse / sampling）

**C1. 反向一步为什么还是高斯分布？**
答：真实后验 $q(x_{t-1}\mid x_t,x_0)$ 由贝叶斯公式拆成 $q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)$ 后乘两个高斯，仍是高斯（配方/精度相加）；均值与方差有解析式。注意给定 $x_0$ 时后验是高斯的，而边缘 $q(x_{t-1}\mid x_t)$ 严格是混合高斯，$p_\theta$ 用高斯去近似它。

**C2. 写出采样时的 $\mu_\theta$ 公式并解释每一项。**
答：$\mu_\theta(x_t,t)=\dfrac{1}{\sqrt{\alpha_t}}\left(x_t-\dfrac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right)$。$\epsilon_\theta$ 是网络预测的噪声；系数 $\beta_t/\sqrt{1-\bar\alpha_t}$ 把「总噪声 $\epsilon$」折算到这一步应去掉的噪声量；除以 $\sqrt{\alpha_t}$ 还原到 $x_{t-1}$ 的尺度。等价地也可先估 $\hat x_0$，再用 $x_{t-1}=c_1x_t+c_2\hat x_0$（$c_1=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}$，$c_2=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}$）。

**C3. 采样时每一步都加噪吗？最后一步为什么特殊？**
答：$t=T,\dots,2$ 时 $x_{t-1}=\mu_\theta+\sqrt{\beta_t}\,z$，$z\sim\mathcal N(0,I)$；$t=1$ 时直接 $x_0=\mu_\theta$，不再加噪（对应 $p_\theta(x_0\mid x_1)$，最后要干净图）。$t=1$ 时后验均值就是 $x_0$ 的预测。

**C4. 训练只做一步，为什么生成要走 1000 步？**
答：训练有 $x_0$，用闭式可直接跳到任意 $t$，一次预测噪声就能算 loss 并反传；生成时没有 $x_0$，只能从纯噪声出发，每一步只去掉一小部分噪声、走一小步，所以必须逆序走完 $T$ 步（DDIM 的跳步是后续改进）。

## D. 训练循环 vs 采样循环

**D1. 口述训练循环 5 步（不看代码）。**
答：① 取 batch $x_0$ → ② 随机 $t\sim\{1..T\}$、$\epsilon\sim\mathcal N(0,I)$ → ③ 闭式加噪 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$ → ④ 网络预测 $\epsilon_\theta(x_t,t)$，算 $\mathrm{MSE}(\epsilon_\theta,\epsilon)$ → ⑤ `zero_grad / backward / step` 更新。

**D2. 口述采样循环 5 步（不看代码）。**
答：① $x_T\sim\mathcal N(0,I)$ → ② for $t=T$ downto 1：预测 $\epsilon_\theta=\text{model}(x_t,t)$ → ③ 算 $\mu_\theta$（或 $\hat x_0$）→ ④ $t>1$ 时 $x_{t-1}=\mu_\theta+\sqrt{\beta_t}z$，$t=1$ 时 $x_0=\mu_\theta$ → ⑤ 输出并裁剪到 $[-1,1]$。

**D3. 训练和采样都调用 `model(x, t)`，区别是什么？**
答：训练：`model.train()`、要梯度、batch 是数据里的不同样本，同时有真实 $x_0,\epsilon$ 作监督；采样：`model.eval()` + `torch.no_grad()`、不要梯度、batch 是同时生成的多张噪声，没有 $x_0$，靠网络反复预测逐步去噪。采样忘了 `no_grad` 会建计算图、占显存变慢（数值不变）；忘了 `eval` 若含卷积分支/BN 会影响结果（本网络用 GroupNorm，影响较小但仍应规范）。

**D4. 论文 $t=1..T$ 与代码下标怎么对应？常见 off-by-one 坑？**
答：数组下标 $i=t-1$（`alphas_cumprod[t-1]` 对应 $\bar\alpha_t$）；训练 `randint(0, T)` 得 $0..T-1$；采样循环 `for t in range(T,0,-1)` 并把 `t-1` 传给模型；$t=1$ 时 `abar[0]` 是 $\bar\alpha_1$，不要用到 `abar[-1]` 当成上一步。上一步 $\bar\alpha_{t-1}$ 在 $t=1$ 时约定为 1。

**D5. 训练 loss 降得很低，但采样图很差，怎么排查？**
答：① 欠训练：2500 步只是小预算 baseline，400 步基本是模糊团；② 采样公式/下标错：重点查 $t=1$ 是否多加噪、$\mu_\theta$ 系数、$t$ 下标；③ 数值不稳：cosine schedule 尾部 $\beta$ 大，需要每步预测 $\hat x_0$ 并裁剪到 $[-1,1]$；④ 权重不对：采样用了 raw 而非 EMA、或忘了 `eval()`；⑤ 只盯 loss：loss 是噪声回归指标，不等价于样本质量，必须配合固定种子的采样网格看。

## E. 一眼检查表（闭卷自测）

- [ ] 能画出训练数据流：$x_0 \to$ 加噪 $\to x_t,t \to$ 网络 $\to \epsilon_\theta \to$ MSE $\to$ 反传
- [ ] 能画出采样数据流：$x_T\sim N(0,I)\to$ 循环 $T\to1$：$\epsilon_\theta\to\mu_\theta\to$ 加噪/不加噪 $\to x_0$
- [ ] 能默写 4 个式子：闭式 $x_t$、$L_{\mathrm{simple}}$、$\mu_\theta$、$x_{t-1}$ 的更新
- [ ] 能解释三句话：为什么闭式、为什么预测噪声、为什么反向每步只走一点
- [ ] 能口述 D1、D2 两个循环，不看书
