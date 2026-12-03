"""CLI entry point for Terrain-Grounded Imagination training on Genesis."""

from __future__ import annotations

import argparse

from .config import load_config
from .trainer import Trainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train 2.5D Terrain-Grounded Imagination (Unitree G1) on Genesis.")
    parser.add_argument("--config", default="config.json", help="Path to JSON experiment config.")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from (overrides config.resume).")
    args = parser.parse_args(argv)
    config = load_config(args.config, resume=args.resume)
    trainer = Trainer(config)
    if config.resume:
        trainer.load(config.resume)
    trainer.run()


if __name__ == "__main__":
    main()
