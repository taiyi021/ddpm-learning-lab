"""Minimal DDPM forward process and training loss (Phase 1).

Notation in code vs. DDPM paper:
  The paper uses t = 1..T.  Arrays here are zero-indexed: index i = t - 1,
  so alphas_cumprod[-1] is \bar{\alpha}_T and t_idx passed to the model is 0..T-1.
"""
import math

import torch
import torch.nn.functional as F


def linear_beta_schedule(T: int, beta_start: float, beta_end: float) -> torch.Tensor:
    """\beta_t linear from beta_start to beta_end, length T (paper t = 1..T)."""
    if T <= 0:
        raise ValueError("T must be positive")
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float32)


def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule (Nichol & Dhariwal 2021):
      \bar\alpha_t = f(t)/f(0), f(t)=cos((t/T + s)/(1+s) * pi/2)^2,
      \beta_t = 1 - \bar\alpha_t / \bar\alpha_{t-1}, clipped to <= 0.999.
    Index i=0..T-1 corresponds to paper t=1..T.
    """
    if T <= 0:
        raise ValueError("T must be positive")
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
    alphas_cumprod_full = f / f[0]
    betas = 1.0 - (alphas_cumprod_full[1:] / alphas_cumprod_full[:-1])
    return betas.clamp(0.0, 0.999).to(torch.float32)


class GaussianDiffusion:
    def __init__(self, T, beta_schedule, beta_start, beta_end,
                 prediction_type="epsilon", device="cpu", cosine_s=0.008):
        if beta_schedule not in ("linear", "cosine"):
            raise NotImplementedError(f"unknown beta_schedule: {beta_schedule}")
        if prediction_type not in ("epsilon", "x0"):
            raise NotImplementedError(f"unknown prediction_type: {prediction_type}")

        self.T = int(T)
        self.beta_schedule = beta_schedule
        self.prediction_type = prediction_type
        self.device = torch.device(device)

        if beta_schedule == "linear":
            self.betas = linear_beta_schedule(self.T, beta_start, beta_end).to(self.device)
        else:
            self.betas = cosine_beta_schedule(self.T, s=cosine_s).to(self.device)
        # \alpha_t = 1 - \beta_t
        self.alphas = 1.0 - self.betas
        # \bar{\alpha}_t = \prod_{s=1}^t \alpha_s  (index 0 corresponds to t=1)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def _extract(self, values: torch.Tensor, t_idx: torch.Tensor, ndim: int) -> torch.Tensor:
        """Gather values[t_idx] and reshape to [B, 1, ..., 1]."""
        out = values.gather(0, t_idx)
        return out.view(-1, *([1] * (ndim - 1)))

    def q_sample(self, x0, t_idx, noise=None):
        """Reparameterized forward: x_t = sqrt(\bar\alpha_t) x_0 + sqrt(1-\bar\alpha_t) eps.

        t_idx: LongTensor [B] with 0-based indices in [0, T-1].
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha_bar = torch.sqrt(self.alphas_cumprod[t_idx]).view(-1, 1, 1, 1)
        sqrt_one_minus = torch.sqrt(1.0 - self.alphas_cumprod[t_idx]).view(-1, 1, 1, 1)
        return sqrt_alpha_bar * x0 + sqrt_one_minus * noise

    def training_loss(self, model, x0, t_idx=None, noise=None):
        """Simple MSE objective.

        prediction_type == "epsilon": E || eps - eps_theta(x_t, t) ||^2
        prediction_type == "x0":      E || x0  - x0_theta(x_t, t)  ||^2
        Note: the two loss magnitudes are NOT directly comparable across targets.
        """
        B = x0.shape[0]
        if t_idx is None:
            t_idx = torch.randint(0, self.T, (B,), device=x0.device, dtype=torch.long)
        if noise is None:
            noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t_idx, noise)
        pred = model(xt, t_idx)
        target = noise if self.prediction_type == "epsilon" else x0
        return F.mse_loss(pred, target)
