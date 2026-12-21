"""DDPM 学习实验：前向加噪、噪声预测网络、训练循环与反向采样。

模块划分：
- diffusion.py : β 调度表、q_sample / q_posterior_mean_variance / p_sample / p_sample_loop
- model.py     : 时间嵌入 + 轻量 U-Net（TinyUNet）
- data.py      : MNIST 数据加载与 [-1, 1] 归一化
- train.py     : 训练循环（python -m src.train）
- sample.py    : 采样与全部实验图表（python -m src.sample）
- visualize.py : 图表样式与绘图函数
- utils.py     : 随机种子、设备、配置读写
"""
