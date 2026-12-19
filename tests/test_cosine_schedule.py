"""Check cosine beta schedule properties and print edge values."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.utils import load_config, set_seed


def main():
    cfg = load_config(str(ROOT / "configs" / "ablation_a_cosine.json"))
    set_seed(cfg["seed"])
    diff = GaussianDiffusion(
        T=cfg["T"], beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        prediction_type=cfg["prediction_type"], device="cpu",
        cosine_s=cfg["cosine_s"],
    )
    T = cfg["T"]
    b = diff.betas
    assert b.shape == (T,) and torch.isfinite(b).all()
    assert torch.all(b > 0) and torch.all(b <= 0.999), "cosine betas out of (0, 0.999]"
    assert torch.all(diff.alphas_cumprod[1:] < diff.alphas_cumprod[:-1]), "not monotone"
    ac_last = diff.alphas_cumprod[-1].item()
    assert 0 < ac_last < 1e-3, f"cosine alpha_bar_T not small: {ac_last}"
    # closed form q_sample with x0=0
    x0 = torch.zeros(2, 1, 28, 28)
    noise = torch.randn_like(x0)
    t_idx = torch.tensor([0, T - 1])
    xt = diff.q_sample(x0, t_idx, noise)
    exp = torch.sqrt(1 - diff.alphas_cumprod[t_idx]).view(-1, 1, 1, 1) * noise
    assert torch.allclose(xt, exp, atol=1e-6)
    n_clip = int((b >= 0.9989).sum().item())
    print("[PASS] test_cosine_schedule")
    print(f"  beta[0]={b[0].item():.8f}, beta[T]={b[-1].item():.6f}, clipped_to_0.999={n_clip}")
    print(f"  alpha_bar[0]={diff.alphas_cumprod[0].item():.8f}, "
          f"alpha_bar[T]={ac_last:.8e}")
    print(f"  betas min/max: {b.min().item():.8f} / {b.max().item():.6f}")


if __name__ == "__main__":
    main()
