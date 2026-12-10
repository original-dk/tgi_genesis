"""Matched thin/thick board evaluation at the same front edge and starting offsets."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .g1 import CONTACT_BODIES, CONTROL_DT, PHYSICS_DT, TERRAIN_NAME_TO_ID
from .play import ParkTerrain, ParkZone, run_play

FRONT_X = 1.58
HALF_SPAN = 1.6


def _board_park(res: float, height: float, width: float, offset: float) -> ParkTerrain:
    origin = (-1.0, -2.0)
    x = origin[0] + np.arange(round(6.0 / res) + 1) * res
    y = origin[1] + np.arange(round(4.0 / res) + 1) * res
    ground = np.zeros((x.size, y.size), dtype=np.float32)
    inside_x = (x >= FRONT_X - 1e-6) & (x <= FRONT_X + width + 1e-6)
    inside_y = np.abs(y) <= HALF_SPAN
    perception = np.where(inside_x[:, None] & inside_y[None, :], height, 0).astype(np.float32)
    board = ((FRONT_X + width / 2, 0.0, height / 2), (width, 2 * HALF_SPAN, height))
    zone = ParkZone("0", "Single board", (offset, 0.0, 0.0), (-1.0, 5.0), (-HALF_SPAN, HALF_SPAN))
    tid = np.full(ground.shape, TERRAIN_NAME_TO_ID["hurdles"], dtype=np.int64)
    return ParkTerrain(
        ground,
        perception,
        np.zeros_like(ground),
        origin,
        res,
        [],
        [board],
        [(FRONT_X + width / 2, width, height)],
        [zone],
        terrain_id=tid,
    )


class BoardMeasurements:
    def __init__(self, height: float, width: float):
        self.height = height
        self.width = width
        self.previous_sole = None
        self.crossing_clearance = None
        self.first_hit_z = None
        self.peak_force = 0.0
        self.impulse = 0.0
        self.reached = False
        self.near_board = False
        self.foot_links = None

    def control_step(self, state: tuple[torch.Tensor, ...], ctx: dict, foot_grid: torch.Tensor) -> None:
        x, y = state[0][0, :2].tolist()
        self.near_board = abs(x - FRONT_X) <= 0.55 and abs(y) <= HALF_SPAN + 0.3
        self.reached |= FRONT_X + self.width + 0.2 <= x and abs(y) <= HALF_SPAN
        sole = ctx["fp"][0, :, None] + torch.einsum("fij,pj->fpi", ctx["rot"][0, 1:3, :, :2], foot_grid)
        if self.previous_sole is not None and self.near_board:
            previous = self.previous_sole
            crossed = (previous[..., 0] < FRONT_X) & (sole[..., 0] >= FRONT_X)
            crossed &= (sole[..., 1].abs() <= HALF_SPAN)
            if crossed.any():
                prev, curr = previous[crossed], sole[crossed]
                t = (FRONT_X - prev[:, 0]) / (curr[:, 0] - prev[:, 0])
                z = prev[:, 2] + t * (curr[:, 2] - prev[:, 2])
                clearance = float(z.min()) - self.height
                if self.crossing_clearance is None or clearance < self.crossing_clearance:
                    self.crossing_clearance = clearance
        self.previous_sole = sole

    def physics_step(self, robot, boards: list) -> None:
        if not self.near_board:
            return
        contacts = robot.get_contacts(with_entity=boards[0])
        a_is_robot = (contacts["geom_a"] >= robot.geom_start) & (contacts["geom_a"] < robot.geom_end)
        link = torch.where(a_is_robot, contacts["link_a"], contacts["link_b"])
        if self.foot_links is None:
            self.foot_links = torch.tensor([robot.get_link(name).idx for name in CONTACT_BODIES], device=link.device)
        on_foot = (link[..., None] == self.foot_links).any(-1)
        pos = contacts["position"]
        at_board = on_foot & contacts["valid_mask"]
        at_front = (pos[..., 0] - FRONT_X).abs() <= 0.01
        force = -torch.where(a_is_robot, contacts["force_a"][..., 0], contacts["force_b"][..., 0])
        opposing_force = force[at_board].clamp_min(0)
        self.impulse += float(opposing_force.sum()) * PHYSICS_DT
        front_force = force[at_board & at_front]
        if front_force.numel():
            peak = float(front_force.max())
            self.peak_force = max(self.peak_force, peak)
            if self.first_hit_z is None and peak >= 30.0:
                self.first_hit_z = float(pos[..., 2][at_board & at_front][front_force.argmax()])

    def result(self) -> dict:
        return {
            "reached": self.reached,
            "front_hit": self.first_hit_z is not None,
            "first_front_hit_z_m": self.first_hit_z,
            "peak_front_opposing_force_n": self.peak_force,
            "board_opposing_impulse_ns": self.impulse,
            "min_sampled_front_crossing_clearance_m": self.crossing_clearance,
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config_amp.json")
    parser.add_argument("--checkpoint", action="append", required=True, help="Repeat to compare checkpoints.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--height", type=float, default=0.10)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--seconds", type=float, default=4.9)
    parser.add_argument("--offsets", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--balance-corridor-gain", action="store_true", help="Test the corridor first-layer gain correction.")
    args = parser.parse_args(argv)
    if min(args.speed, args.height, args.seconds) <= 0 or not all(-0.5 <= x <= 1.0 for x in args.offsets):
        parser.error("Use positive speed, height and duration and starting offsets between -0.5 m and 1 m.")
    config = load_config(args.config, restore_training_config=False)
    torch.set_num_threads(config.num_threads)
    res = float(config.terrain.get("hm_res", 0.04))
    report = {
        "height_m": args.height, "speed_mps": args.speed, "front_x_m": FRONT_X,
        "balance_corridor_gain": args.balance_corridor_gain, "checkpoints": [],
    }
    for checkpoint in args.checkpoint:
        summary = {"checkpoint": str(Path(checkpoint).resolve()), "widths": {}}
        for width in (0.04, 0.12):
            trials = []
            for offset in args.offsets:
                probe = BoardMeasurements(args.height, width)
                end = run_play(
                    config_path=args.config, checkpoint_path=checkpoint, device_str=args.device,
                    start_zone=0, headless_steps=max(1, round(args.seconds / CONTROL_DT)), speed=args.speed,
                    park=_board_park(res, args.height, width, offset),
                    on_control_step=probe.control_step, on_physics_step=probe.physics_step,
                    balance_corridor_gain=args.balance_corridor_gain,
                )
                trials.append({"start_offset_m": offset, **probe.result(), **end})
            summary["widths"][f"{width:.2f}"] = {
                "front_hits": sum(t["front_hit"] for t in trials),
                "reached": sum(t["reached"] for t in trials),
                "trials": trials,
                "median_board_opposing_impulse_ns": statistics.median(
                    t["board_opposing_impulse_ns"] for t in trials
                ),
            }
        report["checkpoints"].append(summary)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
