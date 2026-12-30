"""Per-foot timers sampled on the policy clock. Each environment has its own history."""
import torch


class ContactTiming:
    def __init__(self, num_envs, device, dt):
        self.dt = dt
        self.age = torch.zeros(num_envs, 2, dtype=torch.long, device=device)
        self.contact = torch.zeros_like(self.age, dtype=torch.bool)
        self.full = torch.zeros_like(self.contact)
        self.stance = torch.zeros_like(self.age)
        self.supported = torch.zeros_like(self.age)
        self.enabled = torch.zeros_like(self.contact[:, 0])
        self.last_foot = torch.full_like(self.age[:, 0], -1)

    def reset(self, env_ids):
        # The first enabled sample initializes all counters without inventing an edge.
        self.enabled[env_ids] = False

    def step(self, contact, enabled, stance_s, swing_s, band_s, shoulder_s):
        active = (self.enabled & enabled)[:, None]
        edge = active & (contact != self.contact)
        touch = edge & contact
        lift = edge & ~contact
        unique = touch.sum(1) == 1
        foot = touch[:, 1].long()
        alternate = unique & (self.last_foot >= 0) & (foot != self.last_foot)
        swing = self.age * self.dt
        stance = self.stance * self.dt
        ds = ((stance - stance_s).abs() - band_s).clamp_min(0.)
        da = ((swing - swing_s).abs() - band_s).clamp_min(0.)
        quality = torch.exp(-.5 * (ds.square() + da.square()) / shoulder_s**2)
        valid = touch & (self.stance > 0) & (self.supported >= .8 * self.age) & alternate[:, None]
        # Credit per completed cycle scales with its duration to avoid paying more for cadence alone.
        cycle = stance + swing
        event = (valid * quality * cycle).sum(1) * swing_s**2 / (2 * (stance_s + swing_s) * self.dt)
        self.last_foot = torch.where(unique, foot, self.last_foot)
        self.last_foot.masked_fill_(~active[:, 0] | (touch.sum(1) > 1), -1)
        self.stance = torch.where(lift & self.full, self.age, self.stance)
        self.stance.masked_fill_(~active | touch, 0)
        same = active & ~edge
        self.age = torch.where(same, self.age + 1, 1)
        self.full = (same & self.full) | edge
        other_support = ~contact & contact.flip((1,))
        self.supported = torch.where(same, self.supported, 0) + other_support.long()
        # Small immediate learning signal for a witnessed liftoff, bounded for prolonged one-leg holds.
        elapsed = self.age * self.dt
        late = (elapsed - swing_s - band_s).clamp_min(0.) / shoulder_s
        dense = (other_support * self.full * elapsed.clamp(max=swing_s) * torch.exp(-.5*late.square())).sum(1)
        self.contact = contact.clone()
        self.enabled = enabled.clone()
        return (.8 * event + .2 * dense) * enabled
