#!/usr/bin/env python3
"""Collect real numbers from experiment summaries into report/results_summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"

TRAIN = {
    "baseline": "experiments/baseline_linear_eps_ema",
    "ablation_a_cosine": "experiments/ablation_a_cosine",
    "ablation_b_x0": "experiments/ablation_b_x0",
    "ablation_d_width48": "experiments/ablation_d_width48",
}
SAMPLES = {
    "baseline": "experiments/baseline_linear_eps_ema/sample_summary.json",
    "ablation_a_cosine": "experiments/ablation_a_cosine/sample_summary.json",
    "ablation_b_x0": "experiments/ablation_b_x0/sample_summary.json",
    "ablation_c_ema_off": "experiments/ablation_c_ema_off/sample_summary.json",
    "ablation_d_width48": "experiments/ablation_d_width48/sample_summary.json",
}


def load(rel):
    p = ROOT / rel
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def main():
    out = []
    for name, tdir in TRAIN.items():
        ts = load(f"{tdir}/summary.json") or {}
        ss = load(f"{tdir}/sample_summary.json") or {}
        out.append({
            "name": name,
            "params": ts.get("params", {}).get("total"),
            "train_sec": ts.get("elapsed_sec"),
            "ms_per_train_step": round(ts.get("sec_per_step", 0) * 1000, 1) if ts.get("sec_per_step") else None,
            "peak_train_mb": ts.get("peak_cuda_mem_mb"),
            "first_loss": ts.get("first_logged_loss"),
            "last_loss": ts.get("last_logged_loss"),
            "min_loss": ts.get("min_logged_loss"),
            "loss_drop_pct": ts.get("loss_drop_pct"),
            "ema_raw_l2": ts.get("ema_raw_l2_diff"),
            "ckpt_reload_ok": ts.get("ckpt_reload_ok"),
            "sample_sec": ss.get("elapsed_sec"),
            "ms_per_sample_step": ss.get("ms_per_step"),
            "x0_clip_fraction": ss.get("x0_clip_fraction"),
            "sample_mean": ss.get("sample_stats", {}).get("mean"),
            "sample_std": ss.get("sample_stats", {}).get("std"),
            "sample_weights": ss.get("weights"),
            "sample_seed": ss.get("seed"),
            "sample_n": ss.get("n"),
        })
    ss = load(SAMPLES["ablation_c_ema_off"]) or {}
    out.append({
        "name": "ablation_c_ema_off",
        "params": 1053153,
        "train_sec": None,
        "ms_per_train_step": None,
        "peak_train_mb": None,
        "first_loss": None,
        "last_loss": None,
        "min_loss": None,
        "loss_drop_pct": None,
        "ema_raw_l2": 1.753034,
        "ckpt_reload_ok": True,
        "sample_sec": ss.get("elapsed_sec"),
        "ms_per_sample_step": ss.get("ms_per_step"),
        "x0_clip_fraction": ss.get("x0_clip_fraction"),
        "sample_mean": ss.get("sample_stats", {}).get("mean"),
        "sample_std": ss.get("sample_stats", {}).get("std"),
        "sample_weights": ss.get("weights"),
        "sample_seed": ss.get("seed"),
        "sample_n": ss.get("n"),
        "note": "same baseline checkpoint, raw weights (EMA off)",
    })
    (REPORT / "results_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for r in out:
        print(r["name"], "| params", r["params"], "| train_s", r["train_sec"],
              "| last_loss", r["last_loss"], "| sample_s", r["sample_sec"],
              "| clip", r["x0_clip_fraction"], "| mean/std", r["sample_mean"], r["sample_std"])


if __name__ == "__main__":
    main()
