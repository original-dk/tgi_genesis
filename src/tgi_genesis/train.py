"""CLI entry point for flat-ground InstantAMP training on Genesis."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .trainer import Trainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train flat-ground 8-mode Conditional InstantAMP (Unitree G1) on Genesis.")
    parser.add_argument("--config", default="config_amp.json", help="Path to JSON experiment config.")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from (overrides config.resume).")
    parser.add_argument("--iterations", type=int, help="Override the absolute ending iteration.")
    parser.add_argument("--log-dir", type=Path, help="Override the output directory.")
    parser.add_argument("--turn-progress-weight", type=float, help="Override turn reward weight (0 for baseline).")
    parser.add_argument("--turn-drift-weight", type=float, help="Max fractional slow-turn discount (0 for control).")
    parser.add_argument("--sym-coef", type=float, help="Override policy mirror loss coefficient (0 disables it).")
    args = parser.parse_args(argv)
    config = load_config(args.config, resume=args.resume, sym_coef=args.sym_coef)
    if args.iterations is not None:
        config.iterations = args.iterations
    if args.log_dir is not None:
        config.log_dir = str(args.log_dir.resolve())
    if args.turn_progress_weight is not None:
        config.reward["w_turn_progress"] = args.turn_progress_weight
    if args.turn_drift_weight is not None:
        config.reward["turn_drift_weight"] = args.turn_drift_weight
    trainer = Trainer(config)
    if config.resume:
        trainer.load(config.resume)
    trainer.run()


if __name__ == "__main__":
    main()
