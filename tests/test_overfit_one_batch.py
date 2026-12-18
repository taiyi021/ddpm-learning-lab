"""Single-batch overfit smoke test: proves forward/loss/backward/optimizer chain works."""
import csv
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diffusion import GaussianDiffusion
from src.model import SmallUNet
from src.utils import (
    count_parameters, ensure_dir, env_info, get_device, load_config,
    resolve_path, set_seed, write_json,
)


def main():
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    mc = cfg["model"]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # [0,1] -> [-1,1]
    ])
    data_root = resolve_path(cfg["data_root"])
    train_set = datasets.MNIST(root=str(data_root), train=True, download=False, transform=transform)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(
        train_set, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=0, drop_last=True, generator=gen,
    )
    x0, _ = next(iter(loader))
    x0 = x0.to(device)
    assert x0.shape == (cfg["batch_size"], 1, 28, 28), f"unexpected batch shape {tuple(x0.shape)}"
    assert x0.min() >= -1.0 - 1e-6 and x0.max() <= 1.0 + 1e-6, "normalization range check failed"

    model = SmallUNet(
        T=cfg["T"],
        base_channels=mc["base_channels"],
        time_emb_dim=mc["time_emb_dim"],
        groups=mc["groups"],
    ).to(device)
    params = count_parameters(model)
    diffusion = GaussianDiffusion(
        T=cfg["T"], beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        prediction_type=cfg["prediction_type"], device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )

    out_dir = ensure_dir(resolve_path(cfg["out_dir"]))
    csv_path = out_dir / "loss.csv"
    steps = cfg["overfit_steps"]
    log_every = cfg["log_every"]
    assert steps % log_every == 0, "overfit_steps must be divisible by log_every"

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    running = 0.0
    t0 = time.perf_counter()
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        for step in range(1, steps + 1):
            t_idx = torch.randint(0, cfg["T"], (x0.shape[0],), device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            loss = diffusion.training_loss(model, x0, t_idx=t_idx, noise=noise)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip_norm"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip_norm"]))
            optimizer.step()

            running += loss.item()
            if step % log_every == 0:
                avg = running / log_every
                running = 0.0
                rows.append((step, avg))
                writer.writerow([step, f"{avg:.6f}"])
                print(f"step {step:4d} | loss {avg:.4f}", flush=True)
    elapsed = time.perf_counter() - t0

    first_loss = rows[0][1]
    last_loss = rows[-1][1]
    ratio = last_loss / first_loss
    assert all(torch.isfinite(torch.tensor(v)) for _, v in rows), "non-finite loss"
    assert last_loss < 0.5 * first_loss, (
        f"loss did not drop enough: first={first_loss:.4f}, last={last_loss:.4f}, ratio={ratio:.3f}"
    )

    summary = {
        "experiment": cfg["experiment"],
        "config_path": cfg.get("_config_path"),
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "env": env_info(device),
        "git_commit_at_run": env_info(device).get("git_commit"),
        "params": params,
        "dataset": {"name": "MNIST", "train_size": len(train_set), "batch_shape": list(x0.shape)},
        "overfit_steps": steps,
        "elapsed_sec": round(elapsed, 3),
        "sec_per_step": round(elapsed / steps, 4),
        "first_logged_loss": round(first_loss, 6),
        "last_logged_loss": round(last_loss, 6),
        "last_over_first": round(ratio, 4),
        "loss_drop_pct": round((1.0 - ratio) * 100.0, 2),
        "peak_cuda_mem_mb": (
            round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 1)
            if device.type == "cuda" else None
        ),
    }
    write_json(out_dir / "summary.json", summary)
    print("[PASS] test_overfit_one_batch")
    print(f"  first logged loss={first_loss:.4f}, last={last_loss:.4f}, "
          f"drop={summary['loss_drop_pct']:.1f}%, ratio={ratio:.3f}")
    print(f"  elapsed={elapsed:.2f}s ({elapsed / steps * 1000:.1f} ms/step), "
          f"peak_cuda_mem={summary['peak_cuda_mem_mb']} MB")
    print(f"  wrote {csv_path} and summary.json")


if __name__ == "__main__":
    main()
