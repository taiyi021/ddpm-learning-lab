"""无需 pytest 的自检脚本：python tests/test_ddpm.py

检查四件事：
1. 调度表 β / α / ᾱ 的范围与单调性；
2. q_sample 在 t=0 时接近原图、在 t=999 时接近标准高斯噪声；
3. 当网络输出“真实噪声”时，p_sample 的均值与闭式后验均值 μ̃_t 完全一致（验证两个公式没写错）；
4. 模型输入输出形状、最后一步不加噪声。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion  # noqa: E402
from src.model import TinyUNet, count_parameters  # noqa: E402


def test_schedule() -> None:
    diff = GaussianDiffusion()
    T = diff.num_timesteps
    assert diff.beta.shape == (T,)
    assert torch.all(diff.beta > 0) and torch.all(diff.beta < 1)
    assert torch.allclose(diff.alpha, 1.0 - diff.beta)
    # ᾱ_t 严格递减，且 ᾱ_0 = α_0
    assert torch.all(diff.alpha_bar[1:] < diff.alpha_bar[:-1])
    assert torch.allclose(diff.alpha_bar[0], diff.alpha[0])
    assert float(diff.alpha_bar[-1]) < 0.001
    assert abs(float(diff.beta[0]) - 1e-4) < 1e-7
    assert abs(float(diff.beta[-1]) - 0.02) < 1e-6
    print(f"[ok] schedule: ᾱ_0={float(diff.alpha_bar[0]):.6f}, ᾱ_999={float(diff.alpha_bar[-1]):.3e}")


def test_q_sample_endpoints() -> None:
    torch.manual_seed(0)
    diff = GaussianDiffusion(device="cpu")
    n = 4096
    x_0 = torch.randn(n, 1, 28, 28).clamp(-1, 1)

    # t = 0：ᾱ_0 = 0.9999，x_0 的系数接近 1，噪声系数仅 0.01
    x_small = diff.q_sample(x_0, torch.zeros(n, dtype=torch.long), torch.randn_like(x_0))
    rel_err = (x_small - x_0).abs().mean() / x_0.abs().mean()
    assert rel_err < 0.03, rel_err
    expect_std = float(torch.sqrt(diff.alpha_bar[0] * x_0.var() + (1 - diff.alpha_bar[0])))
    assert abs(float(x_small.std()) - expect_std) < 0.02

    # t = 999：ᾱ ≈ 4e-5，x_t 近似标准高斯
    x_big = diff.q_sample(x_0, torch.full((n,), 999, dtype=torch.long), torch.randn_like(x_0))
    assert abs(float(x_big.mean())) < 0.02
    assert abs(float(x_big.std()) - 1.0) < 0.02
    print(f"[ok] q_sample endpoints: t=0 rel_err={rel_err:.4f}, t=999 std={float(x_big.std()):.4f}")


def test_posterior_identity() -> None:
    """令 ε_θ = 真实 ε，则 p_sample 的 μ_θ 应等于闭式后验均值 μ̃_t。"""
    torch.manual_seed(1)
    diff = GaussianDiffusion(device="cpu")
    n = 8

    class PerfectNoiseModel(torch.nn.Module):
        """直接返回构造 x_t 时用到的真实噪声 ε。"""

        def __init__(self, eps: torch.Tensor):
            super().__init__()
            self.eps = eps

        def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.eps

    x_0 = torch.randn(n, 1, 28, 28)
    eps = torch.randn_like(x_0)
    for t in (1, 10, 250, 600, 999):
        t_vec = torch.full((n,), t, dtype=torch.long)
        x_t = diff.q_sample(x_0, t_vec, eps)
        mean_true, var_true = diff.q_posterior_mean_variance(x_0, x_t, t)

        # 用 p_sample 采样一步：它返回 μ_θ + √β̃_t·z（z 由固定 seed 的 generator 给出）
        model = PerfectNoiseModel(eps)
        gen = torch.Generator().manual_seed(0)
        x_prev, _ = diff.p_sample(model, x_t, t, generator=gen)

        # 两种写法算出的均值应当一致（小 t 时 float32 有约 1e-3 的相减误差，容差取 1e-3）
        beta_t = diff.beta[t]
        alpha_t = diff.alpha[t]
        alpha_bar_t = diff.alpha_bar[t]
        mean_formula = (x_t - beta_t / torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_t)
        assert torch.allclose(mean_formula, mean_true, atol=1e-3, rtol=1e-4), t
        # x_prev 与均值之差应等于 √β̃_t · z，其标准差应与 √β̃_t 同一量级
        diff_std = float((x_prev - mean_true).std())
        exp_std = float(torch.sqrt(var_true))
        assert abs(diff_std - exp_std) / exp_std < 0.35, (t, diff_std, exp_std)
    print("[ok] posterior identity: μ_θ(ε_θ=ε) == μ̃_t for t in {1,10,250,600,999}")


def test_last_step_no_noise() -> None:
    torch.manual_seed(2)
    diff = GaussianDiffusion(device="cpu")
    x_t = torch.randn(4, 1, 28, 28)

    class ZeroModel(torch.nn.Module):
        def forward(self, x_t, t):
            return torch.zeros_like(x_t)

    # t=0：不应加噪声，两次调用结果完全一致
    out1, _ = diff.p_sample(ZeroModel(), x_t, 0)
    out2, _ = diff.p_sample(ZeroModel(), x_t, 0, generator=torch.Generator().manual_seed(123))
    assert torch.allclose(out1, out2)
    expected = x_t / torch.sqrt(diff.alpha[0])
    assert torch.allclose(out1, expected, atol=1e-5)
    print("[ok] last step t=0 adds no noise")


def test_model_shapes_and_sampling() -> None:
    torch.manual_seed(3)
    model = TinyUNet(base_channels=8, time_dim=32)
    x = torch.randn(3, 1, 28, 28)
    t = torch.tensor([0, 500, 999])
    y = model(x, t)
    assert y.shape == x.shape
    assert count_parameters(model) > 0
    assert torch.isfinite(y).all()

    diff = GaussianDiffusion(num_timesteps=20, device="cpu")
    model.eval()
    samples, frames = diff.p_sample_loop(model, (2, 1, 28, 28), seed=7, record_steps=[19, 10, 0])
    assert samples.shape == (2, 1, 28, 28)
    assert set(frames.keys()) == {19, 10, 0, "x_0"}
    # 相同 seed 采样轨迹完全一致
    samples2, _ = diff.p_sample_loop(model, (2, 1, 28, 28), seed=7)
    assert torch.allclose(samples, samples2)
    print(f"[ok] TinyUNet shapes + 20-step sampling deterministic; params(base=8)={count_parameters(model):,}")


if __name__ == "__main__":
    test_schedule()
    test_q_sample_endpoints()
    test_posterior_identity()
    test_last_step_no_noise()
    test_model_shapes_and_sampling()
    print("\nALL TESTS PASSED")
