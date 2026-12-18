"""Check beta schedule properties and q_sample formula on CPU."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.utils import load_config, set_seed


def main():
    cfg = load_config()
    set_seed(cfg["seed"])

    diff = GaussianDiffusion(
        T=cfg["T"],
        beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"],
        beta_end=cfg["beta_end"],
        prediction_type=cfg["prediction_type"],
        device="cpu",
    )
    T = cfg["T"]

    assert diff.betas.shape == (T,), f"betas shape: {diff.betas.shape}"
    assert torch.isfinite(diff.betas).all(), "betas contain non-finite values"
    assert torch.all(diff.betas > 0) and torch.all(diff.betas < 1), "betas must be in (0, 1)"
    assert abs(diff.betas[0].item() - cfg["beta_start"]) < 1e-7
    assert abs(diff.betas[-1].item() - cfg["beta_end"]) < 1e-7

    assert torch.all(diff.alphas > 0) and torch.all(diff.alphas < 1), "alphas must be in (0, 1)"
    assert torch.all(diff.alphas_cumprod[1:] < diff.alphas_cumprod[:-1]), \
        "alphas_cumprod must be strictly decreasing"

    ac_first = diff.alphas_cumprod[0].item()
    ac_last = diff.alphas_cumprod[-1].item()
    assert 0.0 < ac_last < 1e-3, f"alpha_bar_T too large or invalid: {ac_last}"
    assert abs(ac_first - (1.0 - cfg["beta_start"])) < 1e-6

    # q_sample: shape, finiteness, and closed form when x0 = 0
    x0 = torch.randn(4, 1, 28, 28)
    noise = torch.randn_like(x0)
    t_idx = torch.tensor([0, 1, 500, T - 1], dtype=torch.long)
    xt = diff.q_sample(x0, t_idx, noise)
    assert xt.shape == x0.shape and torch.isfinite(xt).all(), "bad q_sample output"

    zeros = torch.zeros_like(x0)
    xt0 = diff.q_sample(zeros, t_idx, noise)
    expected = torch.sqrt(1.0 - diff.alphas_cumprod[t_idx]).view(-1, 1, 1, 1) * noise
    max_err = (xt0 - expected).abs().max().item()
    assert torch.allclose(xt0, expected, atol=1e-6), f"q_sample(x0=0) mismatch: {max_err}"

    print("[PASS] test_schedule")
    print(f"  T={T}, beta: {diff.betas[0].item():.6f} -> {diff.betas[-1].item():.6f}")
    print(f"  alpha_bar[0]={ac_first:.6f}, alpha_bar[T]={ac_last:.8e}")
    print(f"  sqrt(1-alpha_bar_T)={torch.sqrt(1 - diff.alphas_cumprod[-1]).item():.6f}")
    print(f"  q_sample max abs error (x0=0): {max_err:.3e}")


if __name__ == "__main__":
    main()
