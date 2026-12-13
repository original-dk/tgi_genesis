"""Fixed-size circular replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from .g1 import NUM_FEET, NUM_JOINTS, STATE_DIM, XI_DIM

BUFFER_FIELDS = {
    "s": (STATE_DIM, torch.float32),
    "s1": (STATE_DIM, torch.float32),
    "a": (NUM_JOINTS, torch.float32),
    "a_prev": (NUM_JOINTS, torch.float32),
    "c1": (NUM_FEET, torch.float32),
    "cmd": (3, torch.float32),
    "xi": (XI_DIM, torch.float32),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
    "f1": ((NUM_FEET, 3), torch.float32),
}


class ReplayBuffer:
    def __init__(
        self, capacity: int, num_envs: int, device: str | torch.device, *,
        hurdle_replay: str = "off", seed: int = 0,
    ):
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.fields = dict(BUFFER_FIELDS)
        if hurdle_replay not in {"off", "observe", "balanced", "oversample"}:
            raise ValueError(f"Unknown hurdle replay mode: {hurdle_replay}")
        self.hurdle_replay = hurdle_replay
        if hurdle_replay != "off":
            self.fields["hurdle_bucket"] = ((), torch.uint8)
            self.hurdle_counts = torch.zeros(5, dtype=torch.long, device=self.device)
        if hurdle_replay in {"balanced", "oversample"}:
            self.hurdle_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.data: dict[str, torch.Tensor] = {}
        for name, (shape, dtype) in self.fields.items():
            full_shape = (capacity, num_envs) + ((shape,) if isinstance(shape, int) else shape)
            self.data[name] = torch.zeros(full_shape, dtype=dtype, device=self.device)
        self.ptr = 0
        self.size = 0
        self.num_added = 0
        self.row_stamp = torch.full((capacity,), -1, dtype=torch.long, device=self.device)

    def add(self, transition: dict[str, torch.Tensor]) -> None:
        for name in self.fields:
            self.data[name][self.ptr] = transition[name]
        if self.hurdle_replay != "off":
            labels = transition["hurdle_bucket"]
            if self.hurdle_replay == "oversample":
                self.hurdle_counts[0] += (labels == 1).sum()
                self.hurdle_counts[1] += (labels == 2).sum()
            else:
                self.hurdle_counts[0] += (labels % 2 == 1).sum()
                self.hurdle_counts[1] += ((labels > 0) & (labels % 2 == 0)).sum()
        self.row_stamp[self.ptr] = self.num_added
        self.num_added += 1
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _row(self, ages: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to storage row."""
        return (self.ptr - self.size + ages) % self.capacity

    def sample_windows(
        self,
        batch_size: int,
        window_length: int,
        keys: tuple[str, ...] = ("s", "s1", "a", "a_prev", "xi", "c1", "done", "f1"),
        recent: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``window_length``-step windows; returns dict of (B, k, ...) tensors and validity mask (B, k)."""
        max_start = self.size - window_length + 1
        lo = max(0, self.size - recent) if recent is not None else 0
        lo = min(lo, max_start - 1)
        start_ages = torch.randint(lo, max_start, (batch_size,), device=self.device)
        env_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        rows = self._row(start_ages.unsqueeze(-1) + torch.arange(window_length, device=self.device))
        envs = env_idx.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, envs] for key in keys}

        done_f = out["done"].float()
        jump = ((out["s"][:, 1:, 7:13] - out["s1"][:, :-1, 7:13]).abs().amax(-1) > 1e-4).float()
        brk = torch.clamp(done_f[:, :-1] + jump, max=1.0)
        out["mask"] = torch.cumprod(torch.cat((torch.ones(batch_size, 1, device=self.device), 1.0 - brk), -1), -1)
        return out

    def sample_starts(
        self,
        batch_size: int,
        history_length: int = 2,
        keys: tuple[str, ...] = ("s", "a_prev", "xi", "cmd", "c1"),
        *,
        hurdle_oversample: float = 0.0,
        hurdle_root_only: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Sample imagination start points plus their short history (oldest first)."""
        ages = torch.randint(0, self.size, (batch_size,), device=self.device)
        env_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        if self.hurdle_replay == "balanced":
            self._balance_hurdle_starts(ages, env_idx)
        elif self.hurdle_replay == "oversample" and hurdle_oversample > 0.0:
            self._oversample_hurdle_starts(ages, env_idx, hurdle_oversample, root_only=hurdle_root_only)
        row = self._row(ages)
        if self.hurdle_replay != "off":
            labels = self.data["hurdle_bucket"][row, env_idx]
            if self.hurdle_replay == "oversample":
                self.hurdle_counts[2] += (labels == 1).sum()
                self.hurdle_counts[3] += (labels == 2).sum()
            else:
                self.hurdle_counts[2] += (labels % 2 == 1).sum()
                self.hurdle_counts[3] += ((labels > 0) & (labels % 2 == 0)).sum()
        ep_step = self.data["ep_step"][row, env_idx].long()
        back = torch.arange(history_length - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, ages.unsqueeze(-1))
        hist_rows = self._row(ages.unsqueeze(-1) - back)
        hist_envs = env_idx.unsqueeze(-1).expand_as(hist_rows)
        start = {k: self.data[k][row, env_idx] for k in keys}
        history = {k: self.data[k][hist_rows, hist_envs] for k in ("s", "a_prev", "xi", "cmd", "c1")}
        return start, history

    def _balance_hurdle_starts(self, ages: torch.Tensor, envs: torch.Tensor) -> None:
        """Swap surplus starts for the other width in the same height/distance group."""
        label_grid = self.data["hurdle_bucket"]
        labels = label_grid[self._row(ages), envs].long()
        order = labels.argsort(stable=True)
        labels = labels[order]
        partner = torch.where(labels % 2 == 1, labels + 1, (labels - 1).clamp_min(0))
        counts = torch.bincount(labels, minlength=256)
        rank = torch.arange(ages.numel(), device=self.device) - (counts.cumsum(0) - counts)[labels]
        surplus = (counts[labels] - counts[partner]) // 2

        pool_shape = (8 * ages.numel(),)
        draw = {"device": self.device, "generator": self.hurdle_rng}
        pool_ages = torch.randint(self.size, pool_shape, **draw)
        pool_envs = torch.randint(self.num_envs, pool_shape, **draw)
        pool_labels = label_grid[self._row(pool_ages), pool_envs].long()
        pool_counts = torch.bincount(pool_labels, minlength=256)
        replace = (labels > 0) & (rank < surplus) & (pool_counts[partner] > 0)
        targets = partner[replace]
        offsets = pool_counts.cumsum(0) - pool_counts
        draws = (torch.rand(targets.shape, **draw) * pool_counts[targets]).long()
        source = pool_labels.argsort(stable=True)[offsets[targets] + draws]
        slots = order[replace]
        ages[slots], envs[slots] = pool_ages[source], pool_envs[source]
        self.hurdle_counts[4] += slots.numel()

    def _oversample_hurdle_starts(
        self, ages: torch.Tensor, envs: torch.Tensor, ratio: float, *, root_only: bool = False
    ) -> None:
        """Replace ``ratio`` of imagination starts with approach (1/2) or root-risk (2) frames."""
        k = min(ages.numel(), round(ages.numel() * ratio))
        if k <= 0 or self.size == 0:
            return
        pool_shape = (16 * ages.numel(),)
        draw = {"device": self.device, "generator": self.hurdle_rng}
        pool_ages = torch.randint(self.size, pool_shape, **draw)
        pool_envs = torch.randint(self.num_envs, pool_shape, **draw)
        labels = self.data["hurdle_bucket"][self._row(pool_ages), pool_envs]
        mask = (labels == 2) if root_only else (labels > 0)
        if root_only and not mask.any():
            mask = labels > 0
        hits = mask.nonzero(as_tuple=False).squeeze(-1)
        if hits.numel() == 0:
            return
        pick = hits[torch.randint(hits.numel(), (k,), **draw)]
        ages[:k] = pool_ages[pick]
        envs[:k] = pool_envs[pick]
        self.hurdle_counts[4] += k

    def take_hurdle_metrics(self) -> dict[str, int]:
        if self.hurdle_replay == "off":
            return {}
        if self.hurdle_replay == "oversample":
            keys = (
                "hurdle_approach_frames", "hurdle_root_frames",
                "hurdle_approach_starts", "hurdle_root_starts", "hurdle_oversampled_starts",
            )
        else:
            keys = (
                "hurdle_thin_frames", "hurdle_thick_frames",
                "hurdle_thin_starts", "hurdle_thick_starts", "hurdle_rebalanced_starts",
            )
        counts = self.hurdle_counts.tolist()
        self.hurdle_counts.zero_()
        return dict(zip(keys, counts, strict=True))
