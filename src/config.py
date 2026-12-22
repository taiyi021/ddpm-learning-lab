"""【外围工程：AI生成，了解调用接口即可】统一配置读取与消融实验定义。

所有超参数都集中在 configs/experiments.json：
- baseline：基础实验（16 epoch）；
- ablation：5 组消融实验，每个实验只写“相对 baseline 的覆盖项（overrides）”，
  由 get_experiment_config(name) 合并成完整配置。

常用接口：
    get_experiment_config("baseline")          -> 基础实验完整配置
    get_experiment_config("no_time_embedding") -> 某个消融实验完整配置
    get_ablation_specs()                       -> 消融实验列表（原始定义）
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments.json"


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并字典：override 中出现的键覆盖 base，其余保持不变。"""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_raw_config(path: Optional[str] = None) -> Dict[str, Any]:
    """读取原始 JSON 配置（默认 configs/experiments.json）。"""
    cfg_path = Path(path) if path else CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_ablation_specs(path: Optional[str] = None) -> Dict[str, Any]:
    """返回 ablation 段：{"output_dir": ..., "experiments": [...]}。"""
    return load_raw_config(path)["ablation"]


def list_experiment_names(path: Optional[str] = None) -> List[str]:
    raw = load_raw_config(path)
    names = ["baseline"]
    names += [e["name"] for e in raw["ablation"]["experiments"]]
    return names


def get_experiment_config(name: str = "baseline", path: Optional[str] = None) -> Dict[str, Any]:
    """按实验名返回完整配置；name 也可以是一个 JSON 文件路径。"""
    p = Path(name)
    if p.suffix == ".json" and p.exists():
        return json.loads(p.read_text(encoding="utf-8"))

    raw = load_raw_config(path)
    if name == "baseline":
        cfg = copy.deepcopy(raw["baseline"])
        cfg.setdefault("name", "baseline")
        cfg["is_ablation"] = False
        cfg["train_experiment"] = True
        cfg["base_checkpoint"] = None
        return cfg

    ablation = raw["ablation"]
    for spec in ablation["experiments"]:
        if spec["name"] != name:
            continue
        cfg = deep_update(copy.deepcopy(raw["baseline"]), spec.get("overrides", {}))
        cfg["name"] = name
        cfg["is_ablation"] = True
        cfg["group"] = spec.get("group", "")
        cfg["group_label"] = spec.get("group_label", "")
        cfg["label"] = spec.get("label", name)
        cfg["changed"] = spec.get("changed", "")
        cfg["train_experiment"] = bool(spec.get("train", False))
        cfg["base_checkpoint"] = spec.get(
            "base_checkpoint", ablation.get("checkpoint_for_sampling")
        )
        cfg["output_dir"] = f"{ablation['output_dir']}/{name}"
        return cfg
    raise KeyError(f"未知实验名 {name!r}；可选：{list_experiment_names(path)}")


if __name__ == "__main__":
    print("可用实验：")
    for n in list_experiment_names():
        c = get_experiment_config(n)
        print(f"  {n:24s} -> {c['output_dir']}")
