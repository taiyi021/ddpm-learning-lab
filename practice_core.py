"""DDPM 核心代码默写练习（纯 .py 版，PyCharm 里直接右键 Run 即可）。

与 ddpm_core_practice.ipynb 的 6 道题完全一致：
    1. make_schedule            噪声调度表 β, α, ᾱ
    2. q_sample                 前向加噪闭式公式
    3. MyTimeEmbedding.forward  正弦时间步嵌入
    4. training_step            训练一步（①~⑥）
    5. my_p_step                反向一步（均值/方差/最后一步）
    6. my_sampling_timesteps    跳步采样时间表

怎么用：
    1. 先不要看 src/ 里的实现；把每个函数里的 `raise NotImplementedError(...)` 删掉，
       在 `# TODO` 下面写你的代码；
    2. 直接运行本文件（PyCharm 右键 Run）或终端 `python practice_core.py`；
    3. 每题显示 `通过 ✅` 才算过；全过后再合上资料在纸上默写一遍；
    4. 卡住时再看 src/diffusion.py、src/model.py、src/train.py，然后清空重写。

提示：本文件末尾的 `self_check()` 会调用 src/ 里的参考实现来做对照，
      只有“自检”会用到参考实现，做题时请先忽略它们。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# 练习 1：噪声调度表
# 返回 (beta, alpha, alpha_bar)，都是长度 num_timesteps 的 CPU float32 张量。
#   beta  = 从 beta_start 到 beta_end 的等差序列
#   alpha = 1 - beta
#   alpha_bar[t] = alpha[0] * alpha[1] * ... * alpha[t]
# =====================================================================
def make_schedule(num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
    # TODO: 删掉下面这行，写出你的实现
    raise NotImplementedError("请补全 make_schedule")


# =====================================================================
# 练习 2：前向加噪闭式公式
# x_0, noise: (B, C, H, W)；t: (B,) long；alpha_bar: (T,)
# 返回 x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε，形状同 x_0
# =====================================================================
def q_sample(x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alpha_bar: torch.Tensor) -> torch.Tensor:
    # TODO: 把 alpha_bar[t] 变成 (B,1,1,1) 再与 x_0 逐样本广播
    raise NotImplementedError("请补全 q_sample")


# =====================================================================
# 练习 3：正弦时间步嵌入
#   half = dim // 2
#   freqs[i] = exp(-ln(10000) * i / half), i = 0..half-1
#   angles = t[:, None] * freqs[None, :]        # (B, half)
#   embedding = cat([sin(angles), cos(angles)], dim=-1)   # (B, dim)
#   返回 self.mlp(embedding)
# =====================================================================
class MyTimeEmbedding(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = torch.nn.Sequential(torch.nn.Linear(dim, dim), torch.nn.SiLU(), torch.nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # TODO: 删掉下面这行，写出你的实现
        raise NotImplementedError("请补全 MyTimeEmbedding.forward")


# =====================================================================
# 练习 4：训练一步（①~⑥）
#   ① t ~ U{0, ..., T-1}，形状 (B,)；② eps = randn_like(x_0)
#   ③ x_t = diffusion.q_sample(x_0, t, eps)；④ eps_theta = model(x_t, t)
#   ⑤ loss = mse_loss(eps_theta, eps)；⑥ zero_grad → backward → clip_grad_norm_(1.0) → step
#   返回 float(loss.item())
# =====================================================================
def training_step(model, diffusion, optimizer, x_0: torch.Tensor) -> float:
    batch_size = x_0.shape[0]
    # TODO: 删掉下面这行，写出你的实现
    raise NotImplementedError("请补全 training_step")


# =====================================================================
# 练习 5：反向一步（普通一步 t → t-1）
#   eps_theta = model(x_t, t_batch)
#   mean = (x_t - β_t/√(1-ᾱ_t) · eps_theta) / √α_t
#   t == 0（最后一步）：直接返回 (mean, eps_theta)，不加噪声
#   t > 0：β̃_t = β_t (1-ᾱ_{t-1}) / (1-ᾱ_t)，
#          z = randn(x_t.shape, generator=generator).to(x_t.device)
#          返回 (mean + sqrt(β̃_t) * z, eps_theta)
# =====================================================================
@torch.no_grad()
def my_p_step(model, diffusion, x_t: torch.Tensor, t: int, generator):
    # TODO: 删掉下面这行，写出你的实现
    raise NotImplementedError("请补全 my_p_step")


# =====================================================================
# 练习 6：跳步采样时间表
# 返回升序、去重的 int 列表：
#   S >= T 时返回 list(range(T))；否则在 [T-1, 0] 均匀取 S 个点（含端点）并四舍五入。
# 例如 T=1000, S=200 -> [0, 5, 10, ..., 999]，长度 200。
# =====================================================================
def my_sampling_timesteps(num_timesteps: int = 1000, num_sampling_steps: int = 1000):
    # TODO: 删掉下面这行，写出你的实现
    raise NotImplementedError("请补全 my_sampling_timesteps")


# =====================================================================
# 自检（使用 src/ 中的参考实现做对照；做题时无需修改下面代码）
# =====================================================================
def self_check() -> bool:
    from src.diffusion import GaussianDiffusion, make_beta_schedule
    from src.model import SinusoidalTimeEmbedding, TinyUNet

    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, True, ""))
            print(f"通过 ✅ {name}")
        except NotImplementedError as e:
            results.append((name, False, str(e)))
            print(f"未完成 ⬜ {name}：{e}")
        except AssertionError as e:
            results.append((name, False, str(e)))
            print(f"未通过 ❌ {name}：{e}")

    d_cpu = GaussianDiffusion(device="cpu")

    def c1():
        beta, alpha, alpha_bar = make_schedule()
        ref_beta = make_beta_schedule(1000, "linear")
        assert isinstance(beta, torch.Tensor) and beta.shape == (1000,), "beta 应为形状 (1000,) 的 tensor"
        assert torch.allclose(beta, ref_beta, atol=1e-7), "beta 不对：检查 torch.linspace(beta_start, beta_end, num_timesteps)"
        assert torch.allclose(alpha, 1 - ref_beta), "alpha 应为 1 - beta"
        assert torch.allclose(alpha_bar, torch.cumprod(alpha, dim=0), atol=1e-6), "alpha_bar 是累乘 cumprod，不是 cumsum"

    def c2():
        torch.manual_seed(0)
        x_0 = torch.randn(4, 1, 28, 28)
        noise = torch.randn_like(x_0)
        t = torch.tensor([0, 100, 500, 999])
        mine = q_sample(x_0, t, noise, d_cpu.alpha_bar)
        assert mine.shape == x_0.shape, "输出形状应与 x_0 相同"
        assert torch.allclose(mine, d_cpu.q_sample(x_0, t, noise), atol=1e-5), "与闭式公式结果不一致：检查系数与广播"
        mine0 = q_sample(x_0, torch.zeros(4, dtype=torch.long), noise, d_cpu.alpha_bar)
        assert (mine0 - x_0).abs().mean() < 0.02, "t=0 时 x_t 应非常接近 x_0"

    def c3():
        dim = 64
        ref = SinusoidalTimeEmbedding(dim)
        mine = MyTimeEmbedding(dim)
        mine.load_state_dict(ref.state_dict())
        tt = torch.tensor([0, 17, 500, 999])
        out_m, out_r = mine(tt), ref(tt)
        assert out_m.shape == (4, dim), "输出形状应为 (B, dim)"
        assert torch.allclose(out_m, out_r, atol=1e-5), "时间嵌入不一致：检查 freqs 公式、sin/cos 顺序与拼接"
        assert not torch.allclose(out_m[0], out_m[1]), "不同 t 的编码不应相同"

    def c4():
        torch.manual_seed(0)
        d = GaussianDiffusion(device=str(DEVICE))
        m = TinyUNet(base_channels=8, time_dim=32).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x_0 = torch.randn(16, 1, 28, 28, device=DEVICE).clamp(-1, 1)
        before = [p.detach().clone() for p in m.parameters()]
        losses = [training_step(m, d, opt, x_0) for _ in range(10)]
        assert all(isinstance(v, float) for v in losses), "返回值应为 float(loss.item())"
        assert any(not torch.allclose(b, p) for b, p in zip(before, m.parameters())), "参数没有更新：检查 optimizer.step()"
        assert sum(losses[-3:]) / 3 < 0.9 * sum(losses[:3]) / 3, "10 步后 loss 没有明显下降：检查 MSE 的两项与 backward/step"

    def c5():
        torch.manual_seed(1)
        d = GaussianDiffusion(device="cpu")
        net = TinyUNet(base_channels=8, time_dim=32).eval()
        x_t = torch.randn(2, 1, 28, 28)
        out_m, eps_m = my_p_step(net, d, x_t, 500, torch.Generator().manual_seed(0))
        out_r, eps_r = d.p_step(net, x_t, 500, 499, generator=torch.Generator().manual_seed(0))
        assert eps_m.shape == x_t.shape and out_m.shape == x_t.shape, "输出形状应与 x_t 相同"
        assert torch.allclose(eps_m, eps_r, atol=1e-6), "eps_theta 不一致"
        assert torch.allclose(out_m, out_r, atol=1e-5), "t=500 的一步结果不一致：检查 μ 公式与 β̃_t"
        last_m, _ = my_p_step(net, d, x_t, 0, torch.Generator().manual_seed(0))
        last_r, _ = d.p_step(net, x_t, 0, -1)
        assert torch.allclose(last_m, last_r, atol=1e-5), "最后一步 t=0 应只返回均值、不加噪声"
        last_m2, _ = my_p_step(net, d, x_t, 0, torch.Generator().manual_seed(123))
        assert torch.allclose(last_m, last_m2), "t=0 不应消耗随机噪声"

    def c6():
        for S in (1000, 200, 50):
            ts = my_sampling_timesteps(1000, S)
            assert isinstance(ts, list) and all(isinstance(v, int) for v in ts), "应返回 int 列表"
            assert len(ts) == S, f"S={S} 时应恰好 {S} 个时间步，实际 {len(ts)}"
            assert ts == sorted(set(ts)) and ts[0] == 0 and ts[-1] == 999, "应升序、去重、包含 0 和 999"
            assert ts == d_cpu.sampling_timesteps(S), f"S={S} 与库函数结果不一致"

    check("练习 1：调度表 make_schedule", c1)
    check("练习 2：前向加噪 q_sample", c2)
    check("练习 3：时间步嵌入 MyTimeEmbedding", c3)
    check("练习 4：训练一步 training_step", c4)
    check("练习 5：反向一步 my_p_step", c5)
    check("练习 6：跳步时间表 my_sampling_timesteps", c6)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n完成 {passed}/{len(results)} 题。", "全部通过，太棒了！" if passed == len(results) else "继续加油，卡住时再去翻 src/ 对应函数。")
    return passed == len(results)


if __name__ == "__main__":
    print(__doc__)
    self_check()
