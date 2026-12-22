"""DDPM 的扩散数学：β 调度表、前向加噪 q(x_t | x_0)、广义反向一步与采样循环。

时间步约定（代码下标，0-based）
--------------------------------
论文时间步是 t = 1, ..., T；代码数组下标从 0 开始：

    代码下标 t ∈ {0, 1, ..., T-1}   <==>   论文时间步 t_paper = t + 1

- `beta[t]` 对应论文 β_{t+1}，`alpha_bar[t]` 对应论文 ᾱ_{t+1}；
- 论文中的纯噪声 x_T 对应代码里下标 T-1 的含噪结果（T=1000 时为 999）；
- 采样循环从 t = T-1 走到 0；最后一步（下标 0）对应论文的 t=1，不再加噪声；
- 为了统一“1000 步完整采样”和“200 / 50 步跳步采样”，本文件把反向一步写成
  从下标 t 走到下标 s（s < t；s = -1 表示最终的 x_0）。s = t-1 时就是普通的一步。

本文件核心函数（需要能自己敲出）：
    make_beta_schedule / GaussianDiffusion.__post_init__  调度表 β, α, ᾱ
    q_sample                                              前向加噪闭式公式
    p_step                                                反向一步（均值/方差/最后一步）
    p_sample_loop                                         完整采样循环（含跳步）
外围辅助（了解接口即可）：
    predict_x0_from_eps / q_posterior_mean_variance / sampling_timesteps
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import Tensor, nn


# =====================================================================
# 【核心必看：需理解并能自己敲出】 1) 噪声调度表 β_t, α_t, ᾱ_t = Π α_s
# =====================================================================
def make_beta_schedule(
    num_timesteps: int = 1000,
    schedule: str = "linear",
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    cosine_s: float = 0.008,
) -> Tensor:
    """返回长度为 T 的 β 表（代码下标 0..T-1）。

    linear：β_t 从 beta_start 线性增到 beta_end（DDPM 原论文）。
    cosine：Nichol & Dhariwal 的余弦调度。论文定义 ᾱ_t = f(t)/f(0)，
            f(t) = cos(((t/T + s)/(1+s)) · π/2)²，t = 0,1,...,T。
            由于代码下标 t 对应论文 t+1，这里取 alpha_bar_code[t] = f(t+1)/f(0)，
            再由 β_t = 1 - ᾱ_t / ᾱ_{t-1}（令 ᾱ_{-1} = 1）反推 β_t，并裁剪到 [1e-4, 0.999]。
    """
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)

    if schedule == "cosine":
        steps = torch.arange(num_timesteps + 1, dtype=torch.float64)  # 论文 t = 0..T
        f = torch.cos(((steps / num_timesteps) + cosine_s) / (1.0 + cosine_s) * (math.pi / 2.0)) ** 2
        alpha_bar = f[1:] / f[0]                                      # 论文 ᾱ_1..ᾱ_T → 代码下标 0..T-1
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])  # 含 ᾱ_{-1}=1
        beta = 1.0 - alpha_bar / alpha_bar_prev
        return beta.clamp(1e-4, 0.999).to(torch.float32)

    raise ValueError(f"未知 schedule: {schedule!r}，可选 'linear' 或 'cosine'")


@dataclass
class GaussianDiffusion:
    """线性 / 余弦 β 调度的 DDPM 扩散过程（前向加噪 + 反向采样）。"""

    num_timesteps: int = 1000
    schedule: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 0.02
    cosine_s: float = 0.008
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)

        # ---- 【核心必看：需理解并能自己敲出】 调度表 ----------------------------
        # ① 方差表 β_t（长度 T；linear 或 cosine）
        beta = make_beta_schedule(
            self.num_timesteps,
            schedule=self.schedule,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            cosine_s=self.cosine_s,
        ).to(self.device)
        # ② α_t = 1 - β_t
        alpha = 1.0 - beta
        # ③ ᾱ_t = α_0 · α_1 · ... · α_t（累乘 cumprod，单调递减；不是 cumsum！）
        alpha_bar = torch.cumprod(alpha, dim=0)

        self.beta = beta
        self.alpha = alpha
        self.alpha_bar = alpha_bar
        # 提前开根号，q_sample / p_step 直接用
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
        # ------------------------------------------------------------------ end

    # ------------------------------------------------------------------
    # 【核心必看：需理解并能自己敲出】 2) 前向加噪闭式采样 q(x_t | x_0)
    # ------------------------------------------------------------------
    def q_sample(self, x_0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε。

        参数
        ----
        x_0   : (B, C, H, W) 干净图片（本实验归一化到 [-1, 1]）
        t     : (B,) 每个样本各自的时间步下标（long，取值 0..T-1）
        noise : (B, C, H, W) 标准高斯噪声 ε ~ N(0, I)
        """
        # 把 (B,) 的系数变成 (B, 1, 1, 1)，才能与 (B, C, H, W) 逐样本广播相乘
        view_shape = (-1,) + (1,) * (x_0.dim() - 1)
        sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(view_shape)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(view_shape)
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    # ------------------------------------------------------------------
    # 【外围工程：AI生成，了解调用接口即可】 教学辅助函数
    # ------------------------------------------------------------------
    def predict_x0_from_eps(self, x_t: Tensor, t: Tensor, eps_theta: Tensor) -> Tensor:
        """由预测噪声反推干净图片：x̂_0 = (x_t - √(1-ᾱ_t) ε_θ) / √ᾱ_t（只用于讲解，不参与采样）。"""
        view_shape = (-1,) + (1,) * (x_t.dim() - 1)
        return (x_t - self.sqrt_one_minus_alpha_bar[t].view(view_shape) * eps_theta) / self.sqrt_alpha_bar[t].view(view_shape)

    def q_posterior_mean_variance(self, x_0: Tensor, x_t: Tensor, t: int) -> Tuple[Tensor, Tensor]:
        """真实后验 q(x_{t-1} | x_t, x_0) 的均值 μ̃_t 与方差 β̃_t（仅 t >= 1 有定义）。

            μ̃_t = (√ᾱ_{t-1} β_t / (1-ᾱ_t)) x_0 + (√α_t (1-ᾱ_{t-1}) / (1-ᾱ_t)) x_t
            β̃_t = β_t (1-ᾱ_{t-1}) / (1-ᾱ_t)
        """
        if t < 1:
            raise ValueError("q(x_{t-1} | x_t, x_0) 只对 t >= 1 有定义（t=0 时没有 x_{-1}）")
        alpha_bar_prev = self.alpha_bar[t - 1]
        beta_t, alpha_t, alpha_bar_t = self.beta[t], self.alpha[t], self.alpha_bar[t]
        coef_x0 = torch.sqrt(alpha_bar_prev) * beta_t / (1.0 - alpha_bar_t)
        coef_xt = torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        posterior_mean = coef_x0 * x_0 + coef_xt * x_t
        posterior_variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        return posterior_mean, posterior_variance

    def sampling_timesteps(self, num_sampling_steps: Optional[int] = None) -> List[int]:
        """采样用的时间步下标（升序）：S>=T 时是 0..T-1；否则在 [0, T-1] 上均匀跳步。"""
        S = self.num_timesteps if num_sampling_steps is None else int(num_sampling_steps)
        if S >= self.num_timesteps:
            return list(range(self.num_timesteps))
        if S < 2:
            raise ValueError("num_sampling_steps 至少为 2")
        ts = torch.linspace(self.num_timesteps - 1, 0, S).round().long().tolist()
        return sorted({int(v) for v in ts})

    @staticmethod
    def _randn_like_cpu_generator(x: Tensor, generator: Optional[torch.Generator]) -> Tensor:
        """在 CPU 上用 generator 生成高斯噪声再搬到设备：保证 CPU/GPU 采样轨迹一致。"""
        return torch.randn(x.shape, generator=generator, dtype=x.dtype).to(x.device)

    # ------------------------------------------------------------------
    # 【核心必看：需理解并能自己敲出】 3) 反向一步：从 x_t 走到 x_s（s 可以是 t-1 或跳步）
    # ------------------------------------------------------------------
    def p_step(
        self,
        model: nn.Module,
        x_t: Tensor,
        t: int,
        s: int,
        reverse_mode: str = "stochastic",
        generator: Optional[torch.Generator] = None,
        prediction_type: str = "epsilon",
    ) -> Tuple[Tensor, Tensor]:
        """反向一步：x_t → x_s（s < t；s = -1 表示最终 x_0）。

        记 ᾱ_t = alpha_bar[t]，ᾱ_s = alpha_bar[s]（s=-1 时 ᾱ_s = 1）：
            α_{t|s} = ᾱ_t / ᾱ_s,   β_{t|s} = 1 - α_{t|s}
            μ = (x_t - β_{t|s}/√(1-ᾱ_t) · ε_θ) / √α_{t|s}
            s >= 0: 方差 = (1-ᾱ_s)/(1-ᾱ_t) · β_{t|s}；随机模式再加 √方差 · z
            s = -1: 最后一步，不加噪声，直接输出均值（即 x_0 的估计）
        当 s = t-1 时，α_{t|s}=α_t，β_{t|s}=β_t，方差就是常见的 β̃_t。

        模型参数化 prediction_type:
            "epsilon": 网络直接输出 ε_θ
            "x0":      网络输出 x̂_0（裁剪到 [-1,1]），再换算 ε_θ = (x_t - √ᾱ_t x̂_0)/√(1-ᾱ_t)
        """
        batch_size = x_t.shape[0]
        # 整个 batch 共用时间步 t；铺成 (B,) 后送入网络的时间嵌入
        t_batch = torch.full((batch_size,), t, dtype=torch.long, device=x_t.device)

        # ① 噪声预测网络：输出形状与 x_t 相同
        model_out = model(x_t, t_batch)
        alpha_bar_t = self.alpha_bar[t]

        if prediction_type == "epsilon":
            eps_theta = model_out
            x0_hat = None
        elif prediction_type == "x0":
            # 预测 x0 的消融：先把输出裁剪到图像范围，再换算成等价的“噪声预测”
            x0_hat = model_out.clamp(-1.0, 1.0)
            eps_theta = (x_t - torch.sqrt(alpha_bar_t) * x0_hat) / torch.sqrt(1.0 - alpha_bar_t)
        else:
            raise ValueError(f"未知 prediction_type: {prediction_type!r}")

        # ② 最后一步：s = -1（走到最终 x_0），不加噪声（noisy_last 故意模拟负索引 bug）
        if s < 0:
            if prediction_type == "x0":
                mean = x0_hat                               # 直接取 x̂_0
            else:
                mean = (x_t - self.beta[t] / torch.sqrt(1.0 - alpha_bar_t) * eps_theta) / torch.sqrt(self.alpha[t])
            if reverse_mode == "noisy_last":
                # 【故意写错的消融】alpha_bar[-1] 会取到最后一个元素 ᾱ_{T-1} ≈ 4e-5，
                # 算出的方差接近 1，相当于在最后一步又加了一份标准高斯噪声！
                alpha_bar_wrong_prev = self.alpha_bar[-1]
                variance_wrong = self.beta[t] * (1.0 - alpha_bar_wrong_prev) / (1.0 - alpha_bar_t)
                noise = self._randn_like_cpu_generator(x_t, generator)
                return mean + torch.sqrt(variance_wrong) * noise, eps_theta
            return mean, eps_theta

        # ③ 一般的一步（s >= 0，允许 s 比 t-1 小——用于 200 / 50 步跳步采样）
        alpha_bar_s = self.alpha_bar[s]
        alpha_ts = alpha_bar_t / alpha_bar_s          # α_{t|s}
        beta_ts = 1.0 - alpha_ts                      # β_{t|s}
        mean = (x_t - beta_ts / torch.sqrt(1.0 - alpha_bar_t) * eps_theta) / torch.sqrt(alpha_ts)

        if reverse_mode == "deterministic":
            return mean, eps_theta                    # 去掉随机项：z ≡ 0
        if reverse_mode in ("stochastic", "noisy_last"):  # noisy_last 只在最后一步做手脚
            variance = (1.0 - alpha_bar_s) / (1.0 - alpha_bar_t) * beta_ts
            noise = self._randn_like_cpu_generator(x_t, generator)
            return mean + torch.sqrt(variance) * noise, eps_theta
        raise ValueError(f"未知 reverse_mode: {reverse_mode!r}")

    # ------------------------------------------------------------------
    # 【核心必看：需理解并能自己敲出】 4) 完整采样循环
    # ------------------------------------------------------------------
    @torch.no_grad()
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        seed: Optional[int] = None,
        record_steps: Optional[Iterable[int]] = None,
        num_sampling_steps: Optional[int] = None,
        reverse_mode: str = "stochastic",
        prediction_type: str = "epsilon",
        verbose: bool = False,
    ) -> Tuple[Tensor, Dict[object, Tensor]]:
        """从 x_T ~ N(0, I) 出发，按调度表倒序调用 p_step，逐步得到 x_0。

        返回 (x_0, frames)；frames[t] 是“执行第 t 步之前”的 x_t 快照，frames["x_0"] 是最终结果。
        """
        generator: Optional[torch.Generator] = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        # 起点：标准高斯纯噪声（代码下标 T-1，即论文 x_T）
        x_t = torch.randn(shape, generator=generator, dtype=torch.float32).to(self.device)

        timesteps = self.sampling_timesteps(num_sampling_steps)   # 升序，例如 [0, 5, ..., 999] 或 [0..999]
        record_set = set(record_steps or [])
        frames: Dict[object, Tensor] = {}

        # 倒序遍历：从最大下标 T-1 走到 0；每步的目标 s 是“下一个更小的下标”，最后一步 s=-1
        for i in range(len(timesteps) - 1, -1, -1):
            t = timesteps[i]
            s = timesteps[i - 1] if i > 0 else -1
            if t in record_set:
                frames[t] = x_t.detach().cpu().clone()
            x_t, _ = self.p_step(
                model,
                x_t,
                t,
                s,
                reverse_mode=reverse_mode,
                generator=generator,
                prediction_type=prediction_type,
            )
            if verbose and i % max(1, len(timesteps) // 10) == 0:
                print(f"[sample] t={t:4d} -> s={s:4d}  (remaining {i} steps)")

        frames["x_0"] = x_t.detach().cpu().clone()
        return x_t, frames
