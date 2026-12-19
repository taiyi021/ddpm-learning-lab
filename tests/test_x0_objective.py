"""Check x0 vs epsilon target selection in GaussianDiffusion.training_loss."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.utils import load_config, set_seed


class ZeroModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, x, t):
        return x * self.scale


def main():
    cfg = load_config(str(ROOT / "configs" / "ablation_b_x0.json"))
    set_seed(cfg["seed"])
    assert cfg["prediction_type"] == "x0"
    diff = GaussianDiffusion(
        T=cfg["T"], beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        prediction_type="x0", device="cpu",
    )
    x0 = torch.rand(2, 1, 28, 28) * 2 - 1
    noise = torch.randn_like(x0)
    t_idx = torch.tensor([0, 999], dtype=torch.long)
    model = ZeroModel()
    loss_x0 = diff.training_loss(model, x0, t_idx=t_idx, noise=noise)
    expected_x0 = (x0 ** 2).mean()
    assert torch.allclose(loss_x0, expected_x0, atol=1e-6), "x0 target loss mismatch"
    loss_x0.backward()
    assert torch.isfinite(model.scale.grad).all(), "x0 loss grad not finite"

    # epsilon comparison with zero model
    diff_eps = GaussianDiffusion(
        T=cfg["T"], beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        prediction_type="epsilon", device="cpu",
    )
    loss_eps = diff_eps.training_loss(model, x0, t_idx=t_idx, noise=noise)
    assert torch.allclose(loss_eps, (noise ** 2).mean(), atol=1e-6), "eps target loss mismatch"

    print("[PASS] test_x0_objective")
    print(f"  x0 loss (zero model)   = {loss_x0.item():.6f} == mean(x0^2) = {expected_x0.item():.6f}")
    print(f"  eps loss (zero model)  = {loss_eps.item():.6f} == mean(eps^2) = {(noise ** 2).mean().item():.6f}")
    print(f"  grad finite for x0 loss: {bool(torch.isfinite(model.scale.grad).all())}")


if __name__ == "__main__":
    main()
