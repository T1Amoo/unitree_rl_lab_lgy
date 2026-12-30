"""Pure, testable admission rules for the 0.50 -> 0.55 -> 0.60 curriculum."""
import math

LEVELS = (0.50, 0.55, 0.60)
MODES = ('forward', 'zero', 'backward', 'left', 'right', 'turn_left', 'turn_right', 'mixed')


class CycleMean:
    """Non-overlapping full-gait means; discard incomplete/transition windows."""
    def __init__(self, num_envs, device, steps=30):
        import torch
        self.steps = steps
        self.sum = torch.zeros(num_envs,3,device=device)
        self.count = torch.zeros(num_envs,device=device,dtype=torch.long)

    def reset(self, ids):
        self.sum[ids] = 0
        self.count[ids] = 0

    def update(self, error, valid):
        self.reset(~valid)
        self.sum += error*valid[:,None]
        self.count += valid
        ready = self.count == self.steps
        mean = self.sum/self.steps
        self.reset(ready)
        return mean, ready


def admitted(report):
    """Require enough exposure, retain every early failure, and check all modes."""
    if report['stage_updates'] < 1000:
        return False
    if any(n < 100 for n in report['episodes_by_mode']):
        return False
    if report['episodes_by_mode'][0] < 256 or report['forward_measured_episodes'] < 128:
        return False
    values = [report['forward_vx_rmse'], report['forward_vy_rmse'], report['forward_yaw_rmse']]
    if not all(math.isfinite(v) for v in values):
        return False
    return (values[0] <= .10 and values[1] <= .08 and values[2] <= .25
            and max(report['failure_rate_by_mode']) <= .02
            and report['forward_measured_episodes'] / report['episodes_by_mode'][0] >= .90)
