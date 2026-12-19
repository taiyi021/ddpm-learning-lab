"""Phase 2: train baseline DDPM (linear schedule, epsilon prediction, EMA).

Saves:
  - loss.csv (interval-averaged training loss every log_every steps)
  - checkpoints (model + ema + config) every ckpt_every steps and at the end
  - summary.json (env, config, timing, memory, loss summary, ckpt reload check)
"""
import argparse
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
from src.ema import ModelEMA
from src.model import SmallUNet
from src.utils import (
    count_parameters, ensure_dir, env_info, get_device, load_config,
    resolve_path, set_seed, write_json,
)


def save_checkpoint(path, step, model, ema, cfg):
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "ema_num_updates": ema.num_updates,
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "baseline_linear_eps_ema.json"))
    parser.add_argument("--steps", type=int, default=None, help="override config steps (for smoke runs)")
    parser.add_argument("--out-dir", default=None, help="override config out_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["steps"] = int(args.steps)
    if args.out_dir is not None:
        cfg["out_dir"] = args.out_dir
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

    model = SmallUNet(
        T=cfg["T"],
        base_channels=mc["base_channels"],
        time_emb_dim=mc["time_emb_dim"],
        groups=mc["groups"],
    ).to(device)
    ema = ModelEMA(model, decay=cfg["ema_decay"])
    params = count_parameters(model)
    diffusion = GaussianDiffusion(
        T=cfg["T"], beta_schedule=cfg["beta_schedule"],
        beta_start=cfg["beta_start"], beta_end=cfg["beta_end"],
        prediction_type=cfg["prediction_type"], device=device,
        cosine_s=cfg.get("cosine_s", 0.008),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )

    out_dir = ensure_dir(resolve_path(cfg["out_dir"]))
    steps = int(cfg["steps"])
    log_every = int(cfg["log_every"])
    ckpt_every = int(cfg["ckpt_every"])
    assert steps % log_every == 0, "steps must be divisible by log_every"

    print(f"device={device} | train_size={len(train_set)} | params={params['total']:,}", flush=True)
    print(f"steps={steps} batch={cfg['batch_size']} lr={cfg['lr']} ema_decay={cfg['ema_decay']} "
          f"T={cfg['T']} schedule={cfg['beta_schedule']} target={cfg['prediction_type']}", flush=True)

    csv_path = out_dir / "loss.csv"
    rows = []
    running = 0.0
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    data_iter = iter(loader)
    t0 = time.perf_counter()

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        for step in range(1, steps + 1):
            try:
                x0, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x0, _ = next(data_iter)
            x0 = x0.to(device)
            B = x0.shape[0]
            t_idx = torch.randint(0, cfg["T"], (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            loss = diffusion.training_loss(model, x0, t_idx=t_idx, noise=noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip_norm"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip_norm"]))
            optimizer.step()
            ema.update(model)

            loss_val = loss.item()
            if not torch.isfinite(torch.tensor(loss_val)):
                raise RuntimeError(f"non-finite loss at step {step}: {loss_val}")
            running += loss_val

            if step % log_every == 0:
                avg = running / log_every
                running = 0.0
                rows.append((step, avg))
                writer.writerow([step, f"{avg:.6f}"])
                f.flush()
                print(f"step {step:5d} | loss {avg:.4f}", flush=True)

            if ckpt_every and step % ckpt_every == 0:
                save_checkpoint(out_dir / f"ckpt_step{step:04d}.pt", step, model, ema, cfg)

    elapsed = time.perf_counter() - t0
    final_step = steps
    final_ckpt = out_dir / f"ckpt_step{final_step:04d}.pt"
    if not final_ckpt.exists():
        save_checkpoint(final_ckpt, final_step, model, ema, cfg)
    save_checkpoint(out_dir / "ckpt_last.pt", final_step, model, ema, cfg)

    # Metrics
    first_loss = rows[0][1]
    last_loss = rows[-1][1]
    min_loss = min(v for _, v in rows)
    with torch.no_grad():
        ema_l2 = 0.0
        for pe, p in zip(ema.ema.parameters(), model.parameters()):
            ema_l2 += torch.sum((pe - p) ** 2).item()
        ema_l2 = ema_l2 ** 0.5

    # Checkpoint reload check: fresh model + EMA-free forward at boundary timesteps
    reload_ok = False
    try:
        ckpt = torch.load(out_dir / "ckpt_last.pt", map_location=device)
        test_model = SmallUNet(
            T=cfg["T"], base_channels=mc["base_channels"],
            time_emb_dim=mc["time_emb_dim"], groups=mc["groups"],
        ).to(device).eval()
        test_model.load_state_dict(ckpt["model"])
        x_dummy = torch.randn(4, 1, 28, 28, device=device)
        with torch.no_grad():
            for t in (0, 500, cfg["T"] - 1):
                t_idx = torch.full((4,), t, dtype=torch.long, device=device)
                y = test_model(x_dummy, t_idx)
                assert y.shape == x_dummy.shape and torch.isfinite(y).all()
        reload_ok = True
    except Exception as e:  # noqa: BLE001
        print(f"checkpoint reload check failed: {e}", flush=True)

    summary = {
        "experiment": cfg["experiment"],
        "config_path": cfg.get("_config_path"),
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "env": env_info(device),
        "git_commit_at_run": env_info(device).get("git_commit"),
        "params": params,
        "dataset": {"name": "MNIST", "train_size": len(train_set), "batch_size": cfg["batch_size"]},
        "steps": steps,
        "elapsed_sec": round(elapsed, 3),
        "sec_per_step": round(elapsed / steps, 4),
        "first_logged_loss": round(first_loss, 6),
        "last_logged_loss": round(last_loss, 6),
        "min_logged_loss": round(min_loss, 6),
        "loss_drop_pct": round((1.0 - last_loss / first_loss) * 100.0, 2),
        "ema_decay": cfg["ema_decay"],
        "ema_num_updates": ema.num_updates,
        "ema_raw_l2_diff": round(ema_l2, 6),
        "peak_cuda_mem_mb": (
            round(torch.cuda.max_memory_allocated(device) / 1024 ** 2, 1)
            if device.type == "cuda" else None
        ),
        "checkpoints": sorted(p.name for p in out_dir.glob("ckpt_*.pt")),
        "ckpt_reload_ok": reload_ok,
    }
    write_json(out_dir / "summary.json", summary)
    with open(out_dir / "command.txt", "w", encoding="utf-8") as f:
        f.write('PYTHON="D:/conda_envs/pytorch/python.exe" bash scripts/run_phase2.sh\n')
        f.write(f"python src/train.py --config {args.config}\n")

    print("[Phase 2] training done")
    print(f"  first logged loss={first_loss:.4f}, last={last_loss:.4f}, "
          f"min={min_loss:.4f}, drop={summary['loss_drop_pct']:.1f}%")
    print(f"  elapsed={elapsed:.2f}s ({elapsed / steps * 1000:.1f} ms/step), "
          f"peak_cuda_mem={summary['peak_cuda_mem_mb']} MB")
    print(f"  ema_raw_l2_diff={ema_l2:.4f}, ema_updates={ema.num_updates}, reload_ok={reload_ok}")
    print(f"  outputs in {out_dir}")


if __name__ == "__main__":
    main()
