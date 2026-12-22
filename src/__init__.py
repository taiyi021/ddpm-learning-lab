"""DDPM 学习实验包。

核心文件（需理解并能自己敲出）：
- src/diffusion.py : 调度表、q_sample、p_step、p_sample_loop
- src/model.py     : SinusoidalTimeEmbedding、ResBlock.forward、TinyUNet.forward
- src/train.py     : train_experiment 内层训练循环（①~⑦）

外围工程文件（AI 生成，了解接口即可）：
- src/config.py、data.py、utils.py、metrics.py、visualize.py、sample.py、ablation.py、main.py
"""
