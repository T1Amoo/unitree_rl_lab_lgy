"""Rate each foot's completed stance from the time series of sole-region loads."""
import math

import torch


FULL_SHARE = .15
COVERAGE_SHARE = .05
MIN_REGION_N = 1.
MIN_LOAD_BW = .20
MIN_SWING_S = .06
MIN_STANCE = .80
MAX_STANCE = 1.60
EXPIRY_CYCLES = 1.30


def sample_quality(loads, weight_n):
    total = loads[..., 0]
    weakest = loads[..., 1:].amin(dim=-1)
    fraction = (weakest / (FULL_SHARE * total).clamp_min(MIN_REGION_N)).clamp(0., 1.)
    covered = weakest >= (COVERAGE_SHARE * total).clamp_min(MIN_REGION_N)
    return (total >= MIN_LOAD_BW * weight_n[:, None]) * (.65 * fraction + .35 * covered)


class StepLoadHistory:
    """One score per foot at liftoff, retained for at most one stride plus timing margin."""

    def __init__(self, num_envs, device, dt, period):
        self.dt = dt
        self.max_age = EXPIRY_CYCLES * period
        # One full cycle covers the longest admissible stance (.55 * period * 1.60).
        size = math.ceil(period / dt) + 2
        self.samples = torch.zeros(num_envs, 2, size, device=device)
        slots = torch.arange(size, device=device)
        self.lags = (slots[:, None] - slots[None, :]).remainder(size) * dt
        self.cursor = 0
        self.prev_elapsed = torch.zeros_like(self.samples[..., 0])
        self.started = torch.zeros_like(self.prev_elapsed, dtype=torch.bool)
        self.planned = torch.zeros_like(self.prev_elapsed)
        self.last_score = torch.zeros_like(self.prev_elapsed)
        self.age = torch.full_like(self.prev_elapsed, self.max_age + dt)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.samples[ids] = 0.
        self.prev_elapsed[ids] = 0.
        self.started[ids] = False
        self.planned[ids] = 0.
        self.last_score[ids] = 0.
        self.age[ids] = self.max_age + self.dt

    def update(self, loads, elapsed, last_stance, prior_air, planned, weight_n, forward):
        active = forward[:, None]
        contact = elapsed > 0.
        # The contact clock can restart between two consecutive policy ticks.
        new_contact = contact & ((self.prev_elapsed == 0.) | (elapsed < self.prev_elapsed + self.dt * .5))
        ended = (self.prev_elapsed > 0.) & (~contact | new_contact)

        # Compute on the previous sample ring, whose cursor is the last sample before liftoff.
        relative_time = self.prev_elapsed[..., None] - self.lags[self.cursor]
        duration = last_stance[..., None]
        middle = (relative_time >= .25 * duration) & (relative_time <= .75 * duration)
        samples = middle.sum(dim=-1)
        score = (self.samples * middle).sum(dim=-1) / samples.clamp_min(1)
        # Brief stances cannot earn the full credit by providing fewer good samples.
        score *= (last_stance / self.planned.clamp_min(self.dt)).clamp(0., 1.)
        complete = self.started & (last_stance >= MIN_STANCE * self.planned)
        complete &= (last_stance <= MAX_STANCE * self.planned) & (samples >= 3)
        self.last_score = torch.where(ended, score * complete, self.last_score)
        self.age = torch.where(ended, 0., self.age + self.dt)
        valid = active & (self.age <= self.max_age)
        self.last_score *= valid

        self.cursor = (self.cursor + 1) % self.samples.shape[-1]
        self.samples[..., self.cursor] = sample_quality(loads, weight_n)
        self.planned = torch.where(new_contact, planned, self.planned)
        # Require an observed touchdown and uninterrupted eligibility up to liftoff.
        self.started = torch.where(new_contact, (prior_air >= MIN_SWING_S) & (elapsed <= self.dt + 1.e-5), self.started)
        self.started &= active & contact
        self.prev_elapsed = elapsed.clone()
        # At a fixed rate, score both feet and give the weaker foot an equal share.
        # A single excellent foot and an absent/unloaded foot receive at most 0.25.
        return .5 * (self.last_score.mean(dim=1) + self.last_score.amin(dim=1))
