"""Check UNet input/output shapes at boundary timesteps and count params."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.model import SmallUNet
from src.utils import count_parameters, get_device, load_config, set_seed


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    mc = cfg["model"]

    model = SmallUNet(
        T=cfg["T"],
        base_channels=mc["base_channels"],
        time_emb_dim=mc["time_emb_dim"],
        groups=mc["groups"],
    ).to(device).eval()
    params = count_parameters(model)

    x = torch.randn(4, 1, 28, 28, device=device)
    with torch.no_grad():
        for t in (0, 1, 500, cfg["T"] - 1):
            t_idx = torch.full((x.shape[0],), t, dtype=torch.long, device=device)
            y = model(x, t_idx)
            assert y.shape == x.shape, f"t={t}: output shape {tuple(y.shape)} != {tuple(x.shape)}"
            assert torch.isfinite(y).all(), f"t={t}: non-finite model output"

    # training_loss with extreme and mixed timesteps
    diff = GaussianDiffusion(
        T=cfg["T"], beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        prediction_type=cfg["prediction_type"], device=device,
    )
    t_idx = torch.tensor([0, 1, 500, cfg["T"] - 1], dtype=torch.long, device=device)
    with torch.no_grad():
        loss = diff.training_loss(model, x, t_idx=t_idx)
    assert loss.ndim == 0 and torch.isfinite(loss).all(), f"bad loss: {loss}"

    print("[PASS] test_shapes")
    print(f"  device={device}")
    print(f"  params total={params['total']:,} ({params['total']/1e6:.3f}M), "
          f"trainable={params['trainable']:,}")
    print(f"  output shape at t=0/1/500/{cfg['T']-1}: [4, 1, 28, 28]")
    print(f"  dummy training_loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
