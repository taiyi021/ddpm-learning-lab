"""【外围工程：AI生成，了解调用接口即可】简单图像质量代理指标（用于消融实验的粗略对照）。

重要说明：这些指标只是 FID / 人工评分的轻量替代，不能完全代表生成质量：
- sharpness（清晰度）：生成图 [0,1] 灰度的平均 |Laplacian|，越大边缘越锐利；模糊的平均脸得分低。
- contrast（对比度）：每张图的像素标准差均值。
- saturation（饱和度）：接近 0 或 1 的像素占比，反映笔画是否“敢画黑画白”。
- diversity（多样性）：64 张图两两之间的平均 L2 距离，衡量样本是否千篇一律。
- low_contrast_tiles：标准差 < 0.10 的“近空白/糊成一团”的图的数量。
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_image_metrics(images_01: np.ndarray) -> Dict[str, float]:
    """images_01: (N, 28, 28) 浮点数组，取值范围 [0, 1]。"""
    imgs = np.asarray(images_01, dtype=np.float32)
    if imgs.ndim == 4:
        imgs = imgs[:, 0]
    n = imgs.shape[0]
    flat = imgs.reshape(n, -1)
    per_img_std = flat.std(axis=1)

    # 4 邻域拉普拉斯（内部像素）
    lap = (
        4.0 * imgs[:, 1:-1, 1:-1]
        - imgs[:, :-2, 1:-1]
        - imgs[:, 2:, 1:-1]
        - imgs[:, 1:-1, :-2]
        - imgs[:, 1:-1, 2:]
    )

    # 两两 L2 距离（用 ‖a-b‖² = ‖a‖² + ‖b‖² - 2a·b 加速）
    sq = (flat**2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (flat @ flat.T)
    np.fill_diagonal(d2, 0.0)
    d2 = np.clip(d2, 0.0, None)
    upper = d2[np.triu_indices(n, k=1)]
    diversity = float(np.sqrt(upper).mean()) if upper.size else 0.0

    return {
        "pixel_mean_01": float(imgs.mean()),
        "pixel_std_01": float(imgs.std()),
        "contrast_mean_std_01": float(per_img_std.mean()),
        "sharpness_mean_abs_laplacian": float(np.abs(lap).mean()),
        "saturation_ratio": float(((imgs < 0.025) | (imgs > 0.975)).mean()),
        "diversity_mean_pairwise_l2": diversity,
        "low_contrast_tiles_std_lt_0.10": int((per_img_std < 0.10).sum()),
        "per_image_std_min": float(per_img_std.min()),
        "per_image_std_mean": float(per_img_std.mean()),
    }
