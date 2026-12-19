"""Phase 3: DDPM ancestral sampling from a checkpoint and sample-grid export.

Sampling uses the EMA (or raw) weights saved in checkpoint. Fixed initial-noise
seed gives paired comparisons across models/ablations.

Numerical stability: with cosine schedule beta_T is clipped to 0.999, so the
last reverse steps have very small alpha_t. We use the standard "clip denoised"
trick: predict x0_hat each step, clamp it to [-1, 1] (fallback to raw output if
--no-clip-denoised), then build the posterior mean in x0 form. For linear
schedule this is nearly identical to the eps-form mean; for cosine it prevents
exploding samples.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.model import SmallUNet
from src.utils import env_info, get_device, resolve_path, set_seed, write_json


@torch.no_grad()
def sample_ddpm(model, diffusion, n=64, seed=123, shape=(1, 28, 28),
                device="cuda", clip_denoised=True):
    """x_T ~ N(0, I); for t = T..1:
       epsilon: x0_hat = (x_t - sqrt(1-alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)
       x0:      x0_hat = model(x_t, t)
       clip x0_hat to [-1, 1] (if clip_denoised)
       mean = c1 * x_t + c2 * clip(x0_hat), with
              c1 = sqrt(alpha_t) * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
              c2 = sqrt(alpha_bar_{t-1}) * beta_t / (1 - alpha_bar_t)
       x_{t-1} = mean + sqrt(beta_t) z (t > 1), else mean.
    Posterior variance convention: sigma_t^2 = beta_t.
    Returns (samples, info).
    """
    pred_type = diffusion.prediction_type
    if pred_type not in ("epsilon", "x0"):
        raise NotImplementedError(f"unsupported prediction_type: {pred_type}")
    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    x = torch.randn(n, *shape, device=dev, generator=gen)
    T = diffusion.T
    betas = diffusion.betas
    alphas = diffusion.alphas
    abar = diffusion.alphas_cumprod

    clipped = 0
    total = 0
    for t in range(T, 0, -1):
        t_idx = torch.full((n,), t - 1, dtype=torch.long, device=dev)
        out = model(x, t_idx)
        ab_t = abar[t - 1]
        if pred_type == "epsilon":
            x0_pred = (x - torch.sqrt(1.0 - ab_t) * out) / torch.sqrt(ab_t)
        else:
            x0_pred = out
        if clip_denoised:
            clipped += int(((x0_pred < -1.0) | (x0_pred > 1.0)).sum().item())
            x0 = x0_pred.clamp(-1.0, 1.0)
        else:
            x0 = x0_pred
        total += x0_pred.numel()

        ab_prev = abar[t - 2] if t > 1 else torch.ones((), device=dev, dtype=abar.dtype)
        beta_t = betas[t - 1]
        c1 = torch.sqrt(alphas[t - 1]) * (1.0 - ab_prev) / (1.0 - ab_t)
        c2 = torch.sqrt(ab_prev) * beta_t / (1.0 - ab_t)
        mean = c1 * x + c2 * x0
        if t > 1:
            z = torch.randn(x.shape, device=dev, generator=gen)
            x = mean + torch.sqrt(beta_t) * z
        else:
            x = mean
    info = {
        "prediction_type": pred_type,
        "clip_denoised": bool(clip_denoised),
        "x0_clip_fraction": round(clipped / max(total, 1), 6),
        "posterior_mean_form": "x0_form",
    }
    return x.clamp(-1.0, 1.0), info


def save_grid(samples: torch.Tensor, path: Path, tile: int = 96, pad: int = 4) -> None:
    n = samples.shape[0]
    side = int(round(math.sqrt(n)))
    if side * side != n:
        raise ValueError(f"n must be a perfect square, got {n}")
    arr = ((samples.detach().cpu().float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    arr = arr.squeeze(1).numpy()
    W = side * tile + (side + 1) * pad
    grid = Image.new("L", (W, W), color=255)
    for i in range(n):
        row, col = divmod(i, side)
        tile_img = Image.fromarray(arr[i]).resize((tile, tile), Image.NEAREST)
        grid.paste(tile_img, (pad + col * (tile + pad), pad + row * (tile + pad)))
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path, format="PNG", dpi=(240, 240))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default=None, help="default: directory of checkpoint")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--tile", type=int, default=96)
    ap.add_argument("--no-clip-denoised", action="store_true",
                    help="disable x0 clipping (only for reproducing unstable cosine behaviour)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    ckpt_path = resolve_path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    mc = cfg["model"]
    model = SmallUNet(
        T=cfg["T"], base_channels=mc["base_channels"],
        time_emb_dim=mc["time_emb_dim"], groups=mc["groups"],
    ).to(device).eval()
    model.load_state_dict(ckpt[args.weights])
    for p in model.parameters():
        p.requires_grad_(False)

    diffusion = GaussianDiffusion(
        T=cfg["T"], beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        prediction_type=cfg["prediction_type"], device=device,
        cosine_s=cfg.get("cosine_s", 0.008),
    )

    out_dir = resolve_path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / "sample_grid.png"
    summary_path = out_dir / "sample_summary.json"
    clip_denoised = not args.no_clip_denoised

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    samples, info = sample_ddpm(
        model, diffusion, n=args.n, seed=args.seed, device=device,
        clip_denoised=clip_denoised,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    assert samples.shape == (args.n, 1, 28, 28) and torch.isfinite(samples).all()

    n_small = min(4, args.n)
    if n_small in (1, 4, 9, 16):
        a, _ = sample_ddpm(model, diffusion, n=n_small, seed=args.seed,
                           device=device, clip_denoised=clip_denoised)
        b, _ = sample_ddpm(model, diffusion, n=n_small, seed=args.seed,
                           device=device, clip_denoised=clip_denoised)
        det_ok = bool(torch.allclose(a, b, atol=1e-4, rtol=0))
        det_diff = float((a - b).abs().max().item())
    else:
        det_ok, det_diff = False, None

    save_grid(samples, grid_path, tile=args.tile)
    summary = {
        "experiment": cfg.get("experiment", "unknown"),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/")
        if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_step": ckpt.get("step"),
        "weights": args.weights,
        "sampler": "ddpm_ancestral",
        "posterior_variance": "beta_t",
        "clip_denoised": info["clip_denoised"],
        "x0_clip_fraction": info["x0_clip_fraction"],
        "prediction_type": info["prediction_type"],
        "seed": args.seed,
        "n": args.n,
        "T": cfg["T"],
        "image_shape": [1, 28, 28],
        "grid_path": str(grid_path.relative_to(ROOT)).replace("\\", "/")
        if grid_path.is_relative_to(ROOT) else str(grid_path),
        "elapsed_sec": round(elapsed, 3),
        "ms_per_step": round(elapsed / cfg["T"] * 1000.0, 2),
        "ms_per_image": round(elapsed / args.n * 1000.0, 2),
        "peak_cuda_mem_mb": (
            round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 1)
            if device.type == "cuda" else None
        ),
        "sample_stats": {
            "mean": round(float(samples.mean().item()), 4),
            "std": round(float(samples.std().item()), 4),
            "min": round(float(samples.min().item()), 4),
            "max": round(float(samples.max().item()), 4),
        },
        "determinism_check": det_ok,
        "determinism_max_abs_diff": det_diff,
        "env": env_info(device),
    }
    write_json(summary_path, summary)
    clip_flag = "" if clip_denoised else " --no-clip-denoised"
    (out_dir / "sample_command.txt").write_text(
        f'PYTHON="D:/conda_envs/pytorch/python.exe" python src/sample.py '
        f'--ckpt {args.ckpt} --seed {args.seed} --n {args.n}{clip_flag}\n',
        encoding="utf-8",
    )
    print("[sample] done")
    print(f"  experiment={summary['experiment']} step={summary['checkpoint_step']} "
          f"weights={args.weights} seed={args.seed} n={args.n} "
          f"pred={info['prediction_type']} clip_denoised={info['clip_denoised']} "
          f"x0_clip_fraction={info['x0_clip_fraction']}")
    print(f"  elapsed={elapsed:.2f}s ({summary['ms_per_step']} ms/step, "
          f"{summary['ms_per_image']} ms/image), peak_mem={summary['peak_cuda_mem_mb']} MB")
    print(f"  stats={summary['sample_stats']} determinism={det_ok} (maxdiff={det_diff})")
    print(f"  wrote {grid_path} and {summary_path}")


if __name__ == "__main__":
    main()
