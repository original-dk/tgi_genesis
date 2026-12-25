"""Fixed-size circular replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from .g1 import NUM_FEET, NUM_JOINTS, STATE_DIM, XI_DIM

CMD_STATE_DIM = 8  # [raw_vx, raw_vy, raw_wz, heading_target, is_heading, is_standing, is_turning, time_left]

BUFFER_FIELDS = {
    "s": (STATE_DIM, torch.float32),
    "s1": (STATE_DIM, torch.float32),
    "a": (NUM_JOINTS, torch.float32),
    "a_prev": (NUM_JOINTS, torch.float32),
    "c1": (NUM_FEET, torch.float32),
    "cmd": (3, torch.float32),
    "cmd_state": (CMD_STATE_DIM, torch.float32),
    "xi": (XI_DIM, torch.float32),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
    "amp_ok": ((), torch.float32),
}


class ReplayBuffer:
    def __init__(
        self, capacity: int, num_envs: int, device: str | torch.device, *,
        turn_window: int = 0, terrain: bool = False, foot_forces: bool = False,
    ):
        self.capacity = capacity
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.fields = dict(BUFFER_FIELDS)
        self.turn_window = turn_window
        if foot_forces:
            self.fields["f1"] = ((NUM_FEET, 3), torch.float32)
            self.fields["f1_peak"] = (NUM_FEET, torch.float32)
        if foot_forces or terrain:
            self.fields["g1"] = (NUM_FEET, torch.float32)
            self.fields["plank_top"] = (NUM_FEET, torch.float32)
        if terrain:
            self.fields.update(
                plank=((), torch.bool),
                recovery=(2, torch.float32),
                c0=(2, torch.float32),
                g0=(2, torch.float32),
            )
        if turn_window:
            self.fields["turn_frame"] = (4, torch.float32)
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
            if name == "g1" and "g1" not in transition:
                self.data[name][self.ptr] = transition["c1"]
            elif name == "g0" and "g0" not in transition:
                self.data[name][self.ptr] = transition["c0"]
            elif name == "plank_top" and "plank_top" not in transition:
                self.data[name][self.ptr].zero_()
            else:
                self.data[name][self.ptr] = transition[name]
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
        keys: tuple[str, ...] | None = None,
        recent: int | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``window_length``-step windows; returns dict of (B, k, ...) tensors and validity mask (B, k)."""
        if keys is None:
            keys = ("s", "s1", "a", "a_prev", "xi", "c1", "done")
            if "f1" in self.fields:
                keys += ("f1",)
            if "f1_peak" in self.fields:
                keys += ("f1_peak",)
            if "g1" in self.fields:
                keys += ("g1",)
            if "plank_top" in self.fields:
                keys += ("plank_top",)
        max_start = self.size - window_length + 1
        lo = max(0, self.size - recent) if recent is not None else 0
        lo = min(lo, max_start - 1)
        start_ages = torch.randint(lo, max_start, (batch_size,), device=self.device)
        if env_ids is not None:
            pick = torch.randint(0, env_ids.shape[0], (batch_size,), device=self.device)
            env_idx = env_ids[pick]
        else:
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
        history_length: int = 10,
        keys: tuple[str, ...] = ("s", "a_prev", "xi", "cmd", "cmd_state", "c1"),
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Sample imagination start points plus their short history (oldest first)."""
        ages = torch.randint(0, self.size, (batch_size,), device=self.device)
        env_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        row = self._row(ages)
        ep_step = self.data["ep_step"][row, env_idx].long()
        back = torch.arange(history_length - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, ages.unsqueeze(-1))
        hist_rows = self._row(ages.unsqueeze(-1) - back)
        hist_envs = env_idx.unsqueeze(-1).expand_as(hist_rows)
        start = {k: self.data[k][row, env_idx] for k in keys}
        history = {k: self.data[k][hist_rows, hist_envs] for k in ("s", "a_prev", "xi", "cmd", "c1")}
        if "g1" in self.fields:
            history["g1"] = self.data["g1"][hist_rows, hist_envs]
        if "plank" in self.fields:
            for k in ("plank", "recovery", "c0", "g0"):
                start[k] = self.data[k][row, env_idx]
            history["amp_ok"] = self.data["amp_ok"][hist_rows, hist_envs]
        if self.turn_window:
            # turn_frame describes s1, so exclude the sampled action's outcome. Never repeat
            # a frame to pad this window: the zero target invalidates incomplete history.
            lag = torch.arange(self.turn_window - 1, 0, -1, device=self.device)[:, None]
            valid = lag <= torch.minimum(ages, ep_step)
            past = self.data["turn_frame"][self._row((ages - lag).clamp_min(0)), env_idx]
            history["turn_frame"] = torch.where(valid.unsqueeze(-1), past, 0.0)
        return start, history
