"""Compare homologous leg trajectories half a V8 gait cycle apart."""
import torch

from isaaclab.managers import ManagerTermBase


class WalkingSymmetry(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        half_steps = env.cfg.gait.period / (2 * env.step_dt)
        self.lag = round(half_steps)
        if abs(half_steps - self.lag) > 1.e-6:
            raise ValueError('V14 needs an integral number of control ticks per half cycle')
        names = [f'joint_{side}{i}' for side in 'RL' for i in range(1, 7)]
        self.ids, found = env.scene['robot'].find_joints(names, preserve_order=True)
        if list(found) != names:
            raise ValueError(f'Unexpected joint order {found}')
        self.signs = torch.tensor([1, -1, -1, 1, 1, -1], device=env.device)
        self.position = torch.zeros(self.lag, env.num_envs, 2, 6, device=env.device)
        self.stance = torch.zeros(self.lag, env.num_envs, 2, dtype=torch.bool, device=env.device)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.last_command = torch.zeros(env.num_envs, 3, device=env.device)
        self.index = 0
        self.rollout_counts = torch.zeros(24, 5, device=env.device)
        self.metric_index = 0

    def reset(self, env_ids=None):
        self.age[slice(None) if env_ids is None else env_ids] = 0
        logs = self._env.extras.get('log')
        if logs is not None:
            total, eligible, alternating, score, error = self.rollout_counts.sum(0).unbind()
            logs['V14_symmetry/eligible_fraction_all'] = eligible / total.clamp_min(1.)
            logs['V14_symmetry/alternating_fraction_of_eligible'] = alternating / eligible.clamp_min(1.)
            logs['V14_symmetry/score_on_valid'] = score / alternating.clamp_min(1.)
            logs['V14_symmetry/joint_rmse_rad_on_valid'] = error / alternating.clamp_min(1.)
            logs['V14_symmetry/valid_samples_last24ticks'] = alternating

    def __call__(self, env, sensor_cfg, sigma_rad, include_marching=False):
        data = env.scene['robot'].data
        q = (data.joint_pos[:, self.ids] - data.default_joint_pos[:, self.ids]).reshape(-1, 2, 6)
        sensor = env.scene.sensors[sensor_cfg.name].data
        z = sensor.net_forces_w[:, sensor_cfg.body_ids, 2]
        # A genuine swing must be unloaded; a small transfer of load between two planted feet cannot score.
        stance = (z > 12.) & ((sensor.current_air_time[:, sensor_cfg.body_ids] > .035).flip(1))
        command = env.command_manager.get_command('base_velocity')
        straight = (command[:, 0].abs() >= .10) & (command[:, 1].abs() <= .12) & (command[:, 2].abs() <= .35)
        if include_marching:
            straight |= (command == 0.).all(1)
        stable = (command - self.last_command).abs().amax(1) < 1.e-5
        self.age[:] = torch.where(straight & stable, self.age + 1, 0).clamp_max(self.lag)
        past = self.position[self.index].flip(1)
        alternate = (stance & self.stance[self.index].flip(1)).any(1)
        error = (q - self.signs * past).square().mean(dim=(1, 2))
        valid = (self.age >= self.lag) & alternate
        score = torch.exp(-error / sigma_rad ** 2) * valid
        self.rollout_counts[self.metric_index] = torch.stack((
            error.new_tensor(q.shape[0]), straight.sum(), valid.sum(), score.sum(), (error.sqrt() * valid).sum()))
        self.metric_index = (self.metric_index + 1) % len(self.rollout_counts)
        self.position[self.index].copy_(q)
        self.stance[self.index].copy_(stance)
        self.last_command.copy_(command)
        self.index = (self.index + 1) % self.lag
        return score
