"""Unit checks for ModelEMA: fixed-point, one-step formula, no-grad."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ema import ModelEMA


def main():
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    ema = ModelEMA(model, decay=0.995)

    assert ema.ema.training is False
    assert all(not p.requires_grad for p in ema.ema.parameters())

    # 1) fixed point: repeated update with unchanged weights leaves ema unchanged
    before = [p.detach().clone() for p in ema.ema.parameters()]
    for _ in range(5):
        ema.update(model)
    for b, e in zip(before, ema.ema.parameters()):
        assert torch.allclose(b, e, atol=1e-7), "EMA drifted on constant model"
    assert ema.num_updates == 5

    # 2) one-step linear formula with new weights
    with torch.no_grad():
        model.weight.add_(1.0)
        model.bias.add_(0.5)
    old_w = ema.ema.weight.detach().clone()
    old_b = ema.ema.bias.detach().clone()
    new_w = model.weight.detach().clone()
    new_b = model.bias.detach().clone()
    ema.update(model)
    exp_w = 0.995 * old_w + 0.005 * new_w
    exp_b = 0.995 * old_b + 0.005 * new_b
    assert torch.allclose(ema.ema.weight, exp_w, atol=1e-7), "EMA weight update mismatch"
    assert torch.allclose(ema.ema.bias, exp_b, atol=1e-7), "EMA bias update mismatch"

    # 3) after many updates ema approaches the (constant) model
    for _ in range(2000):
        ema.update(model)
    assert torch.allclose(ema.ema.weight, new_w, atol=1e-4), "EMA did not converge"

    print("[PASS] test_ema")
    print(f"  decay=0.995, updates={ema.num_updates}")
    print(f"  max |ema_weight - model_weight| after 2000 updates: "
          f"{(ema.ema.weight - new_w).abs().max().item():.2e}")


if __name__ == "__main__":
    main()
