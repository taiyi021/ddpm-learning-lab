"""无需 pytest 的自检脚本：python tests/test_ddpm.py

检查：
1. 调度表：linear / cosine 两种 β、α、ᾱ 的范围与单调性；
2. 前向加噪闭式：t=0 接近原图、t=999 接近标准高斯；
3. 后验恒等式与广义跳步公式：s=t-1 时退化为常见反向一步；跳步公式与解析式一致；
4. 最后一步 s=-1 不加噪声；noisy_last（负索引 bug）确实会引入大方差；
5. 预测 x0 参数化与预测 ε 参数化在确定性模式下等价；
6. 跳步采样 200 / 50 步的调度表长度与端点、采样形状与可复现性；
7. 模型：有/无时间嵌入的形状、参数量、t 被忽略时输出不变；配置合并。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_experiment_config, list_experiment_names  # noqa: E402
from src.diffusion import GaussianDiffusion, make_beta_schedule  # noqa: E402
from src.model import TinyUNet, build_model, count_parameters  # noqa: E402


def test_schedule() -> None:
    for schedule in ("linear", "cosine"):
        diff = GaussianDiffusion(schedule=schedule)
        T = diff.num_timesteps
        assert diff.beta.shape == (T,) and diff.alpha.shape == (T,) and diff.alpha_bar.shape == (T,)
        assert torch.all(diff.beta > 0) and torch.all(diff.beta < 1)
        assert torch.allclose(diff.alpha, 1.0 - diff.beta)
        assert torch.all(diff.alpha_bar[1:] < diff.alpha_bar[:-1])          # 严格递减
        assert torch.allclose(diff.alpha_bar[0], diff.alpha[0])             # ᾱ_0 = α_0
        assert torch.allclose(diff.alpha_bar, torch.cumprod(diff.alpha, dim=0))
        assert float(diff.alpha_bar[-1]) < 0.001
    lin = make_beta_schedule(1000, "linear")
    cos = make_beta_schedule(1000, "cosine")
    assert abs(float(lin[0]) - 1e-4) < 1e-7 and abs(float(lin[-1]) - 0.02) < 1e-6
    assert float(cos.max()) <= 0.999 + 1e-6 and float(cos.min()) >= 1e-4 - 1e-6
    # 余弦调度在中期保留更多信号：ᾱ_500 明显高于线性
    d_lin, d_cos = GaussianDiffusion(schedule="linear"), GaussianDiffusion(schedule="cosine")
    assert float(d_cos.alpha_bar[500]) > float(d_lin.alpha_bar[500]) + 0.2
    print(f"[ok] schedule: linear ᾱ_999={float(d_lin.alpha_bar[-1]):.3e}; cosine ᾱ_500={float(d_cos.alpha_bar[500]):.3f}, ᾱ_999={float(d_cos.alpha_bar[-1]):.3e}")


def test_q_sample_endpoints() -> None:
    torch.manual_seed(0)
    diff = GaussianDiffusion(device="cpu")
    n = 4096
    x_0 = torch.randn(n, 1, 28, 28).clamp(-1, 1)

    x_small = diff.q_sample(x_0, torch.zeros(n, dtype=torch.long), torch.randn_like(x_0))
    rel_err = (x_small - x_0).abs().mean() / x_0.abs().mean()
    assert rel_err < 0.03, rel_err
    expect_std = float(torch.sqrt(diff.alpha_bar[0] * x_0.var() + (1 - diff.alpha_bar[0])))
    assert abs(float(x_small.std()) - expect_std) < 0.02

    x_big = diff.q_sample(x_0, torch.full((n,), 999, dtype=torch.long), torch.randn_like(x_0))
    assert abs(float(x_big.mean())) < 0.02
    assert abs(float(x_big.std()) - 1.0) < 0.02
    print(f"[ok] q_sample endpoints: t=0 rel_err={rel_err:.4f}, t=999 std={float(x_big.std()):.4f}")


def test_posterior_and_jump_identity() -> None:
    """真实噪声模型下：p_step 的均值 == 闭式后验均值；跳步 t→s 的均值 == 解析式。"""
    torch.manual_seed(1)
    diff = GaussianDiffusion(device="cpu")
    n = 8

    class FixedOutputModel(torch.nn.Module):
        def __init__(self, out: torch.Tensor):
            super().__init__()
            self.out = out

        def forward(self, x_t, t):
            return self.out

    x_0 = torch.randn(n, 1, 28, 28)
    eps = torch.randn_like(x_0)
    for t in (1, 10, 250, 600, 999):
        x_t = diff.q_sample(x_0, torch.full((n,), t, dtype=torch.long), eps)
        model = FixedOutputModel(eps)
        # 普通一步 s = t-1：p_step 采样 = μ_θ + √β̃_t z
        x_prev, _ = diff.p_step(model, x_t, t, t - 1, generator=torch.Generator().manual_seed(0))
        mean_true, var_true = diff.q_posterior_mean_variance(x_0, x_t, t)
        mean_formula = (x_t - diff.beta[t] / torch.sqrt(1 - diff.alpha_bar[t]) * eps) / torch.sqrt(diff.alpha[t])
        assert torch.allclose(mean_formula, mean_true, atol=1e-3, rtol=1e-4), t
        diff_std = float((x_prev - mean_true).std())
        exp_std = float(torch.sqrt(var_true))
        assert abs(diff_std - exp_std) / exp_std < 0.35, (t, diff_std, exp_std)

        # 跳步 t → s（确定性模式直接返回均值）：与解析式一致
        s = max(0, t - 37) if t >= 37 else 0
        if s < t:
            mean_jump, _ = diff.p_step(model, x_t, t, s, reverse_mode="deterministic")
            alpha_ts = diff.alpha_bar[t] / diff.alpha_bar[s]
            beta_ts = 1 - alpha_ts
            mean_expected = (x_t - beta_ts / torch.sqrt(1 - diff.alpha_bar[t]) * eps) / torch.sqrt(alpha_ts)
            assert torch.allclose(mean_jump, mean_expected, atol=1e-3, rtol=1e-4), (t, s)
            var_expected = (1 - diff.alpha_bar[s]) / (1 - diff.alpha_bar[t]) * beta_ts
            x_jump, _ = diff.p_step(model, x_t, t, s, generator=torch.Generator().manual_seed(0))
            assert abs(float((x_jump - mean_jump).std()) - float(torch.sqrt(var_expected))) / float(torch.sqrt(var_expected)) < 0.35
    print("[ok] posterior identity + generalized jump (t -> s) formulas verified")


def test_last_step_and_noisy_last() -> None:
    torch.manual_seed(2)
    diff = GaussianDiffusion(device="cpu")
    x_t = torch.randn(16, 1, 28, 28)

    class ZeroModel(torch.nn.Module):
        def forward(self, x_t, t):
            return torch.zeros_like(x_t)

    model = ZeroModel()
    out_a, _ = diff.p_step(model, x_t, 0, -1)
    out_b, _ = diff.p_step(model, x_t, 0, -1, generator=torch.Generator().manual_seed(123))
    assert torch.allclose(out_a, out_b)                               # 最后一步不加噪声，确定性
    assert torch.allclose(out_a, x_t / torch.sqrt(diff.alpha[0]), atol=1e-5)

    # noisy_last：故意用负索引 alpha_bar[-1] 计算方差 → 方差≈1，输出被大噪声污染
    noisy, _ = diff.p_step(model, x_t, 0, -1, reverse_mode="noisy_last", generator=torch.Generator().manual_seed(123))
    delta_std = float((noisy - out_a).std())
    assert delta_std > 0.8, delta_std
    print(f"[ok] last step t=0 adds no noise; noisy_last delta std = {delta_std:.3f}")


def test_x0_parameterization_equivalence() -> None:
    """如果网络直接输出 x̂_0，p_step 换算出的均值/输出应与 ε 参数化在网络输出 ε_equiv 时一致。"""
    torch.manual_seed(5)
    diff = GaussianDiffusion(device="cpu")
    x_0 = torch.randn(4, 1, 28, 28).clamp(-1, 1)
    eps = torch.randn_like(x_0)
    t = 300
    x_t = diff.q_sample(x_0, torch.full((4,), t, dtype=torch.long), eps)
    true_eps = (x_t - torch.sqrt(diff.alpha_bar[t]) * x_0) / torch.sqrt(1 - diff.alpha_bar[t])

    class OutModel(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, x_t, t):
            return self.out

    # x0 模式：网络输出 x_0；ε 模式：网络输出等价的 true_eps
    for s in (t - 1, 100, -1):
        gen = torch.Generator().manual_seed(7)
        if s == -1:
            # 直接用理论上一致的 t=0 情形测试最终步
            continue
        out_x0, _ = diff.p_step(OutModel(x_0), x_t, t, s, reverse_mode="deterministic", prediction_type="x0")
        out_eps, _ = diff.p_step(OutModel(true_eps), x_t, t, s, reverse_mode="deterministic", prediction_type="epsilon")
        assert torch.allclose(out_x0, out_eps, atol=1e-3, rtol=1e-4), (s, (out_x0 - out_eps).abs().max())
    # t=0 最终步：x0 模式直接返回裁剪后的 x̂_0
    x_t0 = diff.q_sample(x_0, torch.zeros(4, dtype=torch.long), eps)
    out_final, _ = diff.p_step(OutModel(x_0 + 0.5), x_t0, 0, -1, prediction_type="x0")
    assert torch.allclose(out_final, (x_0 + 0.5).clamp(-1, 1), atol=1e-5)
    print("[ok] x0 parameterization is consistent with epsilon parameterization")


def test_skip_schedules_and_sampling() -> None:
    diff = GaussianDiffusion(device="cpu")
    for S in (1000, 200, 50):
        ts = diff.sampling_timesteps(S)
        assert len(ts) == S, (S, len(ts))
        assert ts[0] == 0 and ts[-1] == 999 and ts == sorted(set(ts))
    assert diff.sampling_timesteps(200)[:3] == [0, 5, 10]
    assert len(diff.sampling_timesteps(50)) == 50

    torch.manual_seed(3)
    model = TinyUNet(base_channels=8, time_dim=32)
    model.eval()
    small = GaussianDiffusion(num_timesteps=20, device="cpu")
    s1, f1 = small.p_sample_loop(model, (2, 1, 28, 28), seed=7, record_steps=[19, 10, 0], num_sampling_steps=20)
    s2, _ = small.p_sample_loop(model, (2, 1, 28, 28), seed=7, num_sampling_steps=20)
    assert s1.shape == (2, 1, 28, 28) and set(f1.keys()) == {19, 10, 0, "x_0"}
    assert torch.allclose(s1, s2)                                    # 同 seed 可复现
    # 跳步采样（10 步）与确定性/末步加噪模式都能跑通且形状正确
    s3, _ = small.p_sample_loop(model, (2, 1, 28, 28), seed=7, num_sampling_steps=10, reverse_mode="deterministic")
    s4, _ = small.p_sample_loop(model, (2, 1, 28, 28), seed=7, num_sampling_steps=10, reverse_mode="noisy_last")
    assert s3.shape == s4.shape == (2, 1, 28, 28)
    # 同 seed 时不同 reverse_mode 的噪声消耗相同 → 初始噪声相同；确定性模式下两个不同 seed 结果不同
    a, _ = small.p_sample_loop(model, (2, 1, 28, 28), seed=1, num_sampling_steps=10, reverse_mode="deterministic")
    b, _ = small.p_sample_loop(model, (2, 1, 28, 28), seed=2, num_sampling_steps=10, reverse_mode="deterministic")
    assert not torch.allclose(a, b)
    print("[ok] skip schedules (1000/200/50) + sampling modes + reproducibility")


def test_model_and_flags() -> None:
    torch.manual_seed(3)
    for use_time in (True, False):
        model = TinyUNet(base_channels=8, time_dim=32, use_time_embedding=use_time)
        y = model(torch.randn(2, 1, 28, 28), torch.tensor([0, 999]))
        assert y.shape == (2, 1, 28, 28) and torch.isfinite(y).all()
    with_time = TinyUNet(base_channels=8, time_dim=32, use_time_embedding=True)
    without = TinyUNet(base_channels=8, time_dim=32, use_time_embedding=False)
    assert count_parameters(with_time) > count_parameters(without)
    assert not any("time" in k for k in without.state_dict().keys())
    # 去掉时间嵌入后，输入相同 x、不同 t 应得到完全相同的输出
    without.eval()
    x = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        y0 = without(x, torch.tensor([0]))
        y1 = without(x, torch.tensor([999]))
    assert torch.allclose(y0, y1)
    print(f"[ok] TinyUNet: params with time={count_parameters(with_time):,}, without={count_parameters(without):,}; t ignored when disabled")


def test_configs() -> None:
    names = list_experiment_names()
    for required in ("baseline", "baseline_8ep", "no_time_embedding", "cosine_schedule", "predict_x0",
                     "sampling_deterministic", "sampling_noisy_last", "sampling_steps_200", "sampling_steps_50"):
        assert required in names
    no_time = get_experiment_config("no_time_embedding")
    assert no_time["model"]["use_time_embedding"] is False and no_time["train"]["epochs"] == 8
    assert no_time["output_dir"] == "outputs/ablation/no_time_embedding"
    cos = get_experiment_config("cosine_schedule")
    assert cos["diffusion"]["schedule"] == "cosine" and cos["model"]["prediction_type"] == "epsilon"
    x0 = get_experiment_config("predict_x0")
    assert x0["model"]["prediction_type"] == "x0"
    det = get_experiment_config("sampling_deterministic")
    assert det["sample"]["reverse_mode"] == "deterministic" and det["train_experiment"] is False
    assert det["base_checkpoint"] == "baseline_8ep"
    assert get_experiment_config("sampling_steps_200")["sample"]["num_sampling_steps"] == 200
    assert get_experiment_config("sampling_steps_50")["sample"]["num_sampling_steps"] == 50
    base = get_experiment_config("baseline")
    assert base["output_dir"] == "outputs/baseline" and base["train"]["epochs"] == 16
    print(f"[ok] configs: {len(names)} experiments; overrides merge correctly")


if __name__ == "__main__":
    test_schedule()
    test_q_sample_endpoints()
    test_posterior_and_jump_identity()
    test_last_step_and_noisy_last()
    test_x0_parameterization_equivalence()
    test_skip_schedules_and_sampling()
    test_model_and_flags()
    test_configs()
    print("\nALL TESTS PASSED")
