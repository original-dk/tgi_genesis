"""Optional synchronized wall-clock timing of consecutive training stages."""

from __future__ import annotations

import time

import torch


class TrainingTimer:
    def __init__(self, enabled: bool, device: str | torch.device):
        self.enabled = enabled
        self.device = torch.device(device)
        self.last_stage_time: float | None = None
        self.stage_seconds: dict[str, float] = {}
        self.iterations = 0

    def timestamp(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def start_iteration(self) -> None:
        if self.enabled:
            self.last_stage_time = self.timestamp()

    def record(self, stage: str) -> None:
        if self.last_stage_time is None:
            return
        now = self.timestamp()
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + (now - self.last_stage_time)
        self.last_stage_time = now

    def end_iteration(self) -> None:
        if self.enabled:
            self.record("other")
            self.last_stage_time = None
            self.iterations += 1

    def report(self) -> dict[str, float]:
        if not self.iterations:
            return {}
        metrics = {f"{stage}_ms": seconds * 1000.0 / self.iterations for stage, seconds in self.stage_seconds.items()}
        metrics["iteration_ms"] = sum(metrics.values())
        self.stage_seconds.clear()
        self.iterations = 0
        return metrics
