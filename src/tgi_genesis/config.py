"""One JSON file is the source of experiment configuration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace


def load_config(path: str | Path = "config.json", resume: str | None = None, *, restore_training_config: bool = True):
    path = Path(path).resolve()
    values = json.loads(path.read_text(encoding="utf-8"))

    values.setdefault("device", "cuda:0")
    values.setdefault("seed", 0)
    values.setdefault("num_threads", 4)
    values.setdefault("resume", None)
    values.setdefault("max_hours", None)
    values.setdefault("profile_speed", False)
    values.setdefault("allow_tf32", True)
    values.setdefault("amp", "none")
    values.setdefault("compile_world_model", True)
    values.setdefault("compile_policy", True)
    values.setdefault("genesis", {
        "enable_self_collision": False,
        "enable_adjacent_collision": False,
        "enable_mujoco_compatibility": True,
        "use_hibernation": False,
    })
    values.setdefault("amp_prior", {"enabled": False})

    if resume is not None:
        values["resume"] = str(Path(resume).resolve())

    for key in ("log_dir", "resume"):
        if values[key] is not None:
            values[key] = str((path.parent / values[key]).resolve())
    if values["amp_prior"].get("enabled"):
        values["amp_prior"] = dict(values["amp_prior"])
        for dkey in ("dataset_path", "stairs_up_dataset_path", "stairs_down_dataset_path", "idle_dataset_path"):
            if values["amp_prior"].get(dkey):
                values["amp_prior"][dkey] = str((path.parent / values["amp_prior"][dkey]).resolve())

    if restore_training_config and values["resume"] is not None:
        import torch

        checkpoint = torch.load(values["resume"], map_location="cpu", weights_only=False)
        saved_config = checkpoint["config"]
        runtime_fields = (
            "device",
            "num_threads",
            "log_dir",
            "resume",
            "iterations",
            "ckpt_every",
            "log_every",
            "max_hours",
            "profile_speed",
            "allow_tf32",
            "amp",
            "compile_world_model",
            "compile_policy",
            "genesis",
            "terrain",
            "amp_prior",
            "reward",
        )
        runtime_config = {name: values[name] for name in runtime_fields}
        merged_policy = dict(saved_config.get("policy", {}))
        if "corridor_scan" in values.get("policy", {}):
            merged_policy["corridor_scan"] = values["policy"]["corridor_scan"]
        merged_wm = dict(saved_config["world_model"])
        if "use_foot_column_contact" in values["world_model"]:
            merged_wm["use_foot_column_contact"] = values["world_model"]["use_foot_column_contact"]
        values = {**values, **saved_config, **runtime_config, "policy": merged_policy, "world_model": merged_wm}

    config = SimpleNamespace(**values)
    if not isinstance(config.world_model.get("use_foot_column_contact", False), bool):
        raise TypeError("world_model.use_foot_column_contact must be a boolean")
    assert config.amp in ("none", "bf16"), "amp must be 'none' or 'bf16'"
    assert config.warmup_steps >= config.world_model["window"] + 1
    assert config.buffer_steps >= config.warmup_steps
    assert config.utd > 0
    assert 0.0 < config.policy["ema"] < 1.0
    assert config.policy["horizon"] * config.policy["batch_size"] >= config.policy["critic_minibatches"]
    assert math.isclose(config.simulation["control_dt"], 0.02) and config.simulation["decimation"] == 4
    assert config.ckpt_every > 0 and config.log_every > 0
    assert config.policy["critic_epochs"] > 0 and config.world_model["batches"] > 0
    return config
