"""CLI entry point for flat-ground InstantAMP training on Genesis."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .trainer import Trainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train flat-ground 7-mode Conditional InstantAMP (Unitree G1) on Genesis.")
    parser.add_argument("--config", default="config_amp.json", help="Path to JSON experiment config.")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from (overrides config.resume).")
    parser.add_argument("--iterations", type=int, help="Override the absolute ending iteration.")
    parser.add_argument("--log-dir", type=Path, help="Override the output directory.")
    args = parser.parse_args(argv)
    config = load_config(args.config, resume=args.resume)
    if args.iterations is not None:
        config.iterations = args.iterations
    if args.log_dir is not None:
        config.log_dir = str(args.log_dir.resolve())
    trainer = Trainer(config)
    if config.resume:
        trainer.load(config.resume)
    trainer.run()


if __name__ == "__main__":
    main()
