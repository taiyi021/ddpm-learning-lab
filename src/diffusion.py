"""DDPM 的扩散数学：β 调度表、前向加噪 q(x_t | x_0)、反向采样 p_θ(x_{t-1} | x_t)。

时间步约定（新手最容易混淆的地方，先看这里）
------------------------------------------------
论文里时间步编号是 t = 1, 2, ..., T；代码数组下标从 0 开始，因此：

    代码下标 t ∈ {0, 1, ..., T-1}   <==>   论文时间步 t_paper = t + 1

- self.beta[t]      对应论文的 β_{t+1}
- self.alpha_bar[t] 对应论文的 ᾱ_{t+1}
- 论文里的纯噪声 x_T，对应代码里“下标 T-1 的加噪结果”（T=1000 时即 x_999）
- 反向采样循环 t = T-1, T-2, ..., 0；最后一步是下标 0（论文 t=1），这一步不再加噪声

下面所有公式都按“代码下标”书写，与代码逐项对应：

    β_t ∈ (0, 1)                      每步加入的噪声方差
    α_t = 1 - β_t
    ᾱ_t = α_0 · α_1 · ... · α_t       累乘（cumprod），单调递减
    q(x_t | x_0) = N(√ᾱ_t · x_0, (1 - ᾱ_t) · I)
    x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε,   ε ~ N(0, I)        ← 重参数化
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
from torch import Tensor, nn


@dataclass
class GaussianDiffusion:
    """线性 β 调度的 DDPM 扩散过程（前向加噪 + 反向采样）。

    参数
    ----
    num_timesteps : 总步数 T（默认 1000）
    beta_start    : β_0（默认 1e-4）
    beta_end      : β_{T-1}（默认 0.02）
    device        : 调度表与采样噪声所在的设备（"cpu" / "cuda"）
    """

    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)

        # ① 方差表 β_t：从 1e-4 线性增加到 0.02，长度 T
        beta = torch.linspace(
            self.beta_start,
            self.beta_end,
            self.num_timesteps,
            dtype=torch.float32,
            device=self.device,
        )
        # ② α_t = 1 - β_t
        alpha = 1.0 - beta
        # ③ ᾱ_t = α_0 · α_1 · ... · α_t（累乘；不是 α_t 的幂，也不是 cumsum）
        alpha_bar = torch.cumprod(alpha, dim=0)

        self.beta = beta
        self.alpha = alpha
        self.alpha_bar = alpha_bar
        # 提前开好根号，q_sample 里就不用反复计算
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    # ------------------------------------------------------------------
    # 前向过程 q：干净图片 x_0 → 任意时刻的含噪图片 x_t
    # ------------------------------------------------------------------
    def q_sample(self, x_0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """重参数化采样 x_t：x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε。

        参数
        ----
        x_0   : (B, C, H, W) 干净图片（本实验已归一化到 [-1, 1]）
        t     : (B,) 每个样本各自的时间步下标（long，取值 0..T-1）
        noise : (B, C, H, W) 标准高斯噪声 ε ~ N(0, I)，与 x_0 同形状

        返回
        ----
        x_t   : (B, C, H, W) 加噪后的图片
        """
        # 把 (B,) 的系数变成 (B, 1, 1, 1)，才能与 (B, C, H, W) 逐样本相乘（广播）
        view_shape = (-1,) + (1,) * (x_0.dim() - 1)
        sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(view_shape)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(view_shape)
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    def predict_x0_from_eps(self, x_t: Tensor, t: Tensor, eps_theta: Tensor) -> Tensor:
        """由预测噪声反推干净图片的估计：x̂_0 = (x_t - √(1-ᾱ_t) · ε_θ) / √ᾱ_t。

        这里 t 是形状为 (B,) 的张量。它说明“预测 ε”与“预测 x_0”是等价的；
        采样循环本身并不需要它，保留它是为了方便对照数学推导。
        """
        view_shape = (-1,) + (1,) * (x_t.dim() - 1)
        return (x_t - self.sqrt_one_minus_alpha_bar[t].view(view_shape) * eps_theta) / self.sqrt_alpha_bar[t].view(view_shape)

    def q_posterior_mean_variance(self, x_0: Tensor, x_t: Tensor, t: int) -> Tuple[Tensor, Tensor]:
        """真实后验 q(x_{t-1} | x_t, x_0) 的均值 μ̃_t 与方差 β̃_t（只对 t >= 1 有定义）。

            μ̃_t = (√ᾱ_{t-1} β_t / (1-ᾱ_t)) x_0 + (√α_t (1-ᾱ_{t-1}) / (1-ᾱ_t)) x_t
            β̃_t = β_t (1 - ᾱ_{t-1}) / (1 - ᾱ_t)

        这个分布是“已知 x_0 时反向一步”的精确后验；网络要学的 p_θ 就是模仿它。
        """
        if t < 1:
            raise ValueError("q(x_{t-1} | x_t, x_0) 只对 t >= 1 有定义（t=0 时没有 x_{-1}）")

        alpha_bar_prev = self.alpha_bar[t - 1]
        beta_t = self.beta[t]
        alpha_t = self.alpha[t]
        alpha_bar_t = self.alpha_bar[t]

        coef_x0 = torch.sqrt(alpha_bar_prev) * beta_t / (1.0 - alpha_bar_t)
        coef_xt = torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)

        posterior_mean = coef_x0 * x_0 + coef_xt * x_t
        posterior_variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        return posterior_mean, posterior_variance

    # ------------------------------------------------------------------
    # 反向过程 p_θ：含噪图片 x_t → 稍微干净一点的 x_{t-1}
    # ------------------------------------------------------------------
    def p_sample(
        self,
        model: nn.Module,
        x_t: Tensor,
        t: int,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, Tensor]:
        """反向一步：用网络预测的噪声 ε_θ，从 x_t 采样 x_{t-1}。

        参数
        ----
        model     : 噪声预测网络，调用 model(x_t, t_batch) 返回 ε_θ
        x_t       : (B, C, H, W) 当前含噪图片
        t         : Python 整数下标（0..T-1）
        generator : 可选 CPU 随机数生成器，用于复现采样结果

        对应公式（t > 0 时）：
            ε_θ = model(x_t, t)
            μ_θ = (x_t - β_t / √(1-ᾱ_t) · ε_θ) / √α_t
            x_{t-1} = μ_θ + √β̃_t · z,   z ~ N(0, I)
        当 t = 0（论文 t=1，最后一步）时不注入噪声：x_0 = μ_θ。
        """
        batch_size = x_t.shape[0]
        # 网络需要知道每个样本的时间步；整个 batch 共用同一个 t，所以铺成 (B,)
        t_batch = torch.full((batch_size,), t, dtype=torch.long, device=x_t.device)

        # ① 噪声预测网络：输入 (x_t, t)，输出预测噪声 ε_θ，形状与 x_t 相同
        eps_theta = model(x_t, t_batch)

        beta_t = self.beta[t]
        alpha_t = self.alpha[t]
        alpha_bar_t = self.alpha_bar[t]

        # ② 用预测噪声算反向高斯分布的均值 μ_θ（见讲义式 (4.4)）
        mean = (x_t - beta_t / torch.sqrt(1.0 - alpha_bar_t) * eps_theta) / torch.sqrt(alpha_t)

        if t > 0:
            # ③ 方差 β̃_t = β_t (1-ᾱ_{t-1}) / (1-ᾱ_t)（见讲义式 (4.3)）
            alpha_bar_prev = self.alpha_bar[t - 1]
            variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
            # 噪声在 CPU 上用 generator 生成再搬到设备：保证 CPU / GPU 采样序列一致
            noise = torch.randn(x_t.shape, generator=generator, dtype=x_t.dtype).to(x_t.device)
            x_prev = mean + torch.sqrt(variance) * noise
        else:
            # ④ 最后一步（t=0）：不再加噪声，直接输出均值
            x_prev = mean

        return x_prev, eps_theta

    @torch.no_grad()
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        seed: Optional[int] = None,
        record_steps: Optional[Iterable[int]] = None,
        verbose: bool = False,
    ) -> Tuple[Tensor, Dict[object, Tensor]]:
        """完整反向生成循环：x_T ~ N(0, I) → x_{T-1} → ... → x_1 → x_0。

        参数
        ----
        model        : 已训练好并切到 eval() 的噪声预测网络
        shape        : 生成张量形状，如 (64, 1, 28, 28)
        seed         : 随机种子；相同 seed 在 CPU/GPU 上得到相同的采样轨迹
        record_steps : 需要保存快照的下标集合（如 {950, 850, ...}），用于画采样过程图
        verbose      : 是否打印进度

        返回
        ----
        x_0    : (B, C, H, W) 最终生成图片，数值范围约 [-1, 1]
        frames : dict，frames[t] 是“进入第 t 步之前”的 x_t 快照（CPU 张量），
                 frames["x_0"] 是循环结束后的最终结果
        """
        generator: Optional[torch.Generator] = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        # 第 0 步：采样纯噪声 x_T ~ N(0, I)。它对应公式里的 x_T，代码下标为 T-1。
        x_t = torch.randn(shape, generator=generator, dtype=torch.float32).to(self.device)

        record_set = set(record_steps or [])
        frames: Dict[object, Tensor] = {}

        # 反向遍历：t = T-1, T-2, ..., 1, 0（共 T 步）
        for t in reversed(range(self.num_timesteps)):
            if t in record_set:
                frames[t] = x_t.detach().cpu().clone()
            # 从 x_t 走一步得到 x_{t-1}；p_sample 内部完成“预测噪声 → 算均值 → 加噪”
            x_t, _ = self.p_sample(model, x_t, t, generator=generator)
            if verbose and t % 100 == 0:
                print(f"[sample] 还剩 t={t:4d} 步")

        frames["x_0"] = x_t.detach().cpu().clone()
        return x_t, frames
