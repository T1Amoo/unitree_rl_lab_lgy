"""Causal comparison of the two legs at corresponding phases of a running stride."""
import math

import torch


def wrap_angle(angle):
    return torch.atan2(angle.sin(), angle.cos())


class PairedStepHistory:
    """Angles are in radians and use mirrored anatomical axes on the two legs."""

    def __init__(self, num_envs, device, period, step_dt):
        self.period = period
        self.step_dt = step_dt
        self.half_delay = period / (2. * step_dt)
        self.max_lag = math.ceil(self.half_delay + 1.)
        self.angles = torch.zeros(self.max_lag + 1, num_envs, 2, 3, device=device)
        self.count = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.touch_age = torch.full((num_envs, 2), 2. * period, device=device)
        self.rows = torch.arange(num_envs, device=device)[:, None]
        self.opposite = torch.tensor([1, 0], device=device)
        self.index = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.count[ids] = 0
        self.touch_age[ids] = 2. * self.period

    def update(self, angles, straight, landing, contact_time):
        self.angles[self.index].copy_(angles)
        self.count = torch.where(straight, self.count + 1, 0).clamp_max(self.max_lag + 1)
        # Only accept landings preceded by a genuine swing inside this command segment.
        landed = landing & (self.count[:, None] * self.step_dt >= .06 + contact_time)
        self.touch_age = torch.where(landed, contact_time, self.touch_age + self.step_dt)
        self.touch_age = torch.where(straight[:, None], self.touch_age, 2. * self.period)

        # Estimate the delay from actual touchdown on the two sides. Use no more than
        # one control tick of correction; timing asymmetry beyond that stays observable.
        separation = self.touch_age[:, 1] - self.touch_age[:, 0]
        recent_pair = (self.touch_age.amax(1) < 1.35 * self.period)
        alternating = (separation.abs() >= .25 * self.period) & (separation.abs() <= .75 * self.period)
        delay_s = torch.stack((separation, -separation), dim=1).remainder(self.period)
        delay = (delay_s / self.step_dt).clamp(self.half_delay - 1., self.half_delay + 1.)
        lo = delay.floor().long()
        fraction = (delay - lo)[..., None]
        near = self.angles[(self.index - lo) % len(self.angles), self.rows, self.opposite]
        far = self.angles[(self.index - lo - 1) % len(self.angles), self.rows, self.opposite]
        delayed = near + fraction * wrap_angle(far - near)
        self.index = (self.index + 1) % len(self.angles)

        # Bounded reward for matching shapes, with a small tolerance for normal stride variation.
        delta = (wrap_angle(angles - delayed).abs() - math.radians(3.)).clamp_min(0.)
        quality = torch.exp(-((delta / math.radians(6.)).square().mean(dim=(1, 2))))
        return quality * (self.count > self.max_lag) * recent_pair * alternating


def check_paired_history():
    """Exercise sign, fractional lag, touchdown timing, gait gating, and separate-env reset."""
    dt, period = .02, .50
    n = 8
    history = PairedStepHistory(n, 'cpu', period, dt)
    eligible = torch.ones(n, dtype=torch.bool)
    shift = torch.full((n, 2), .25, dtype=torch.float64)
    shift[:, 0] = 0.
    shift[1, 1] += dt          # Bounded landing-time variation, still homologous.
    shift[4, 1] = 0.           # Synchronized hops.
    for step in range(100):
        time = step * dt
        age = (time - shift + 1.e-8).remainder(period)
        landing = (age < .08)
        landing[3] = False      # Stationary stance produces no genuine touchdown.
        eligible[5] = not (62 <= step < 68)
        if step == 70:
            history.reset(torch.tensor([6]))
        angles = (.85 * (2. * math.pi * age / period).sin()).float()
        angles = angles.unsqueeze(-1).expand(-1, -1, 3).clone()
        angles[2, 1, 0] += math.radians(14.)
        angles[3] = 0.
        angles[7] = angles[2].flip(0)
        landing[7] = landing[2].flip(0)
        age[7] = age[2].flip(0)
        quality = history.update(angles, eligible, landing, age.float())
        if step >= 42:
            assert quality[0] > .999 and quality[1] > .999
            assert quality[2] < .6 and quality[3] == 0 and quality[4] == 0
            torch.testing.assert_close(quality[2], quality[7], atol=1.e-5, rtol=1.e-5)
        if 62 <= step <= 80:
            assert quality[5] == 0
        if 70 <= step <= 82:
            assert quality[6] == 0
    assert quality[5] > .999 and quality[6] > .999
    history.reset()
    assert not history.count.any() and (history.touch_age > period).all()
