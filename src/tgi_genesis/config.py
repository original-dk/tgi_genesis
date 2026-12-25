"""One JSON file is the source of experiment configuration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

from .plank_rewards import group_scale


def load_config(
    path: str | Path = "config_amp.json",
    resume: str | None = None,
    *,
    restore_training_config: bool = True,
    sym_coef: float | None = None,
):
    path = Path(path).resolve()
    values = json.loads(path.read_text(encoding="utf-8"))
    # Resolve grouped experiment files to the legacy flat RewardConfig fields once.
    reward = values["reward"]
    if "base" in reward:
        base = reward["base"]
        flat = {"base_scale": group_scale(base)}
        for section in ("tracking", "stability", "regularization"):
            spec = base[section]
            for key, value in spec.items():
                if key != "enabled":
                    flat[key] = 0.0 if key.startswith("w_") and not spec["enabled"] else value
        if not base["enabled"]:
            flat["w_turn_progress"] = 0.0
        values["amp_prior"]["lerp"] = group_scale(reward["amp"])
        values["reward"] = {**flat, **{k: reward[k] for k in ("cross", "land", "gates")}}
    if sym_coef is None:
        sym_coef = values["policy"].get("sym_coef")

    if resume is not None:
        values["resume"] = str(Path(resume).resolve())

    for key in ("log_dir", "resume"):
        if values.get(key) is not None:
            values[key] = str((path.parent / values[key]).resolve())
    values["amp_prior"] = dict(values["amp_prior"])
    values["amp_prior"]["dataset_path"] = str((path.parent / values["amp_prior"]["dataset_path"]).resolve())

    if restore_training_config and values.get("resume") is not None:
        import torch

        checkpoint = torch.load(values["resume"], map_location="cpu", weights_only=False)
        saved_config = checkpoint["config"]
        if values["world_model"].get("type", "semi_implicit") != saved_config["world_model"].get("type", "semi_implicit"):
            raise ValueError("Cannot resume across world model types. Use the matching training config.")
        if values["policy"].get("optimizer", "adam") != saved_config["policy"].get("optimizer", "adam"):
            raise ValueError("Policy optimizer mismatch. Start a fresh run or resume with the matching config.")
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
            "command",
            "amp_prior",
            "reward",
        )
        runtime_config = {name: values[name] for name in runtime_fields}
        if values["reward"].get("cross"):
            # Keep trained widths and optimizer settings, but use the terrain update schedule.
            for section, keys in (
                ("policy", ("horizon", "updates", "pg_event")),
                ("world_model", ("batches", "use_foot_column_contact", "wm_gate", "peak_force_weight")),
            ):
                runtime_config[section] = {
                    **saved_config[section],
                    **{key: values[section][key] for key in keys if key in values[section]},
                }
        values = {**values, **saved_config, **runtime_config}

    # Keep the checkpoint's architecture and optimizer settings, but allow a new symmetry experiment.
    if sym_coef is None:
        sym_coef = values["policy"].get("sym_coef", 0.0)
    if not math.isfinite(sym_coef) or sym_coef < 0:
        raise ValueError("policy.sym_coef must be finite and nonnegative")
    values["policy"]["sym_coef"] = sym_coef
    config = SimpleNamespace(**values)
    wm_type = config.world_model.get("type", "semi_implicit")
    if wm_type not in ("semi_implicit", "impulse"):
        raise ValueError(f"Unknown world_model.type: {wm_type}")
    if wm_type == "impulse":
        weight = config.world_model.get("force_weight", 0.0)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Impulse training requires positive world_model.force_weight")
        peak_weight = config.world_model.get("peak_force_weight", 0.0)
        if not math.isfinite(peak_weight) or peak_weight <= 0:
            raise ValueError("Impulse training requires positive world_model.peak_force_weight")
    if not 0 <= config.policy.get("pg_event", 0.0) <= 1:
        raise ValueError("policy.pg_event must be between 0 and 1")
    assert config.amp in ("none", "bf16"), "amp must be 'none' or 'bf16'"
    if hasattr(config, "utd"):
        if hasattr(config, "env_steps") or not 0 < config.utd <= 1:
            raise ValueError("Use either 0 < utd <= 1 or a fixed env_steps count")
    else:
        assert config.env_steps >= 1
    if config.policy.get("optimizer", "adam") not in ("adam", "muon"):
        raise ValueError("policy.optimizer must be adam or muon")
    assert 0.0 <= config.det_share < 1.0
    assert config.warmup_steps >= max(config.world_model["window"] + 1, config.amp_prior["frames"] + 1)
    assert config.buffer_steps >= config.warmup_steps
    assert 0.0 < config.policy["ema"] < 1.0
    assert config.policy["horizon"] * config.policy["batch_size"] >= config.policy["critic_minibatches"]
    assert math.isclose(config.simulation["control_dt"], 0.02) and config.simulation["decimation"] == 4
    assert config.ckpt_every > 0 and config.log_every > 0
    assert config.policy["critic_epochs"] > 0 and config.world_model["batches"] > 0 and config.policy["updates"] > 0
    return config
