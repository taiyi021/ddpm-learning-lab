# 消融实验统一对比表

- 固定预算：seed=42，batch=128，训练 8 epoch = 3744 步（训练型实验）；采样 64 张，初始噪声 seed=123。
- `final_loss` 是各实验**自己的训练目标**在最后 100 步的平均；ε 与 x₀ 的目标量纲不同，两者不可直接比大小（表中标 *）。
- 清晰度 = 生成图平均 |Laplacian|；对比度 = 每图标准差均值；多样性 = 64 张图两两平均 L2 距离；饱和度 = 接近 0/1 的像素占比。它们只是 FID/人工评分的轻量代理。
- 采样型消融（③④）不重新训练，沿用 `baseline_8ep` 的权重。

| 组 | 实验 | 唯一改动 | 最终 loss | 训练耗时(s) | 反向模式 | 采样步数 | 采样耗时(s) | 清晰度 | 对比度 | 多样性 | 饱和度 | 低对比图数 |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 消融基线 | 基线（8ep）（`baseline_8ep`） | —（固定预算：8 epoch） | 0.0245 | 294.5 | stochastic | 1000 | 11.30 | 0.192 | 0.263 | 9.2 | 0.884 | 0 |
| ① 时间步条件 | 无时间嵌入（`no_time_embedding`） | model.use_time_embedding: true → false | 0.0258 | 292.1 | stochastic | 1000 | 10.43 | 0.221 | 0.264 | 9.7 | 0.750 | 0 |
| ② 噪声调度 | 余弦 β（`cosine_schedule`） | diffusion.schedule: linear → cosine | 0.0410 | 304.4 | stochastic | 1000 | 11.28 | 0.173 | 0.265 | 8.9 | 0.898 | 0 |
| ⑤ 预测目标 | 预测 x0（`predict_x0`） | model.prediction_type: epsilon → x0 | 0.1476* | 291.3 | stochastic | 1000 | 10.83 | 0.204 | 0.267 | 9.4 | 0.885 | 0 |
| ③ 反向采样噪声 | 确定性反向（`sampling_deterministic`） | sample.reverse_mode: stochastic → deterministic | 0.0245（沿用） | — | deterministic | 1000 | 10.07 | 0.025 | 0.045 | 0.9 | 0.984 | 64 |
| ③ 反向采样噪声 | 末步加噪*（`sampling_noisy_last`） | sample.reverse_mode: stochastic → noisy_last | 0.0245（沿用） | — | noisy_last | 1000 | 10.81 | 1.026 | 0.328 | 12.6 | 0.535 | 0 |
| ④ 采样步数 | 跳步 200（`sampling_steps_200`） | sample.num_sampling_steps: 1000 → 200 | 0.0245（沿用） | — | stochastic | 200 | 2.17 | 0.186 | 0.265 | 9.1 | 0.886 | 0 |
| ④ 采样步数 | 跳步 50（`sampling_steps_50`） | sample.num_sampling_steps: 1000 → 50 | 0.0245（沿用） | — | stochastic | 50 | 0.54 | 0.184 | 0.258 | 9.1 | 0.879 | 0 |

> 指标定义与解读见讲义第 6 章；`*` 表示预测目标是 x₀，损失与 ε 目标的数值不可直接比较。
