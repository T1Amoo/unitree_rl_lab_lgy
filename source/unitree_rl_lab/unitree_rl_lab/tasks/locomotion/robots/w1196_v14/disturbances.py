"""Finite horizontal disturbances acting on the base while the feet remain in contact dynamics."""
import math

import torch
from isaaclab.envs.mdp import push_by_setting_velocity
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse


def recovery_end(env):
    if not hasattr(env, '_v14_recovery_end'):
        env._v14_recovery_end = torch.zeros_like(env.episode_length_buf)
    return env._v14_recovery_end


def reset_recovery(env, env_ids):
    recovery_end(env)[env_ids] = 0
    # The original V8 base-mass event already ran for these same environments.
    # PhysX exposes masses on CPU; copy only reset rows to the GPU once per episode.
    robot = env.scene['robot']
    if not hasattr(env, '_v14_mass_fractions'):
        env._v14_mass_fractions = torch.empty((env.num_envs, robot.num_bodies, 1), device=env.device)
    rows = slice(None) if env_ids is None else env_ids.cpu()
    masses = robot.root_physx_view.get_masses()[rows].to(env.device)
    target = slice(None) if env_ids is None else env_ids
    env._v14_mass_fractions[target] = (masses / masses.sum(1, keepdim=True)).unsqueeze(-1)


def velocity_kick(env, env_ids, velocity_range):
    push_by_setting_velocity(env, env_ids, velocity_range)
    end = recovery_end(env)
    end[env_ids] = torch.maximum(end[env_ids], env.episode_length_buf[env_ids] + round(.65 / env.step_dt))


def relaxation(env):
    """An exogenous recovery interval, tapering during the final 0.3 s."""
    return ((recovery_end(env) - env.episode_length_buf) * (env.step_dt / .30)).clamp(0., 1.)


class HorizontalPerturbation(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene['robot']
        self.body_ids, _ = self.robot.find_bodies('base')
        if len(self.body_ids) != 1:
            raise ValueError('Expected exactly one base')
        self.mass = self.robot.data.default_mass.sum(1).to(env.device)
        self.weight = self.mass * abs(env.cfg.sim.gravity[2])
        self.dt = env.step_dt
        self.next_start = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.start = torch.full_like(self.next_start, -1000)
        self.length = torch.ones_like(self.next_start)
        self.anchor = torch.zeros(env.num_envs, 2, device=env.device)
        self.drift = torch.zeros_like(self.anchor)
        self.direction = torch.zeros_like(self.anchor)
        self.is_tether = torch.zeros_like(self.next_start, dtype=torch.bool)
        self.is_long = torch.zeros_like(self.is_tether)
        self.is_strong = torch.zeros_like(self.is_tether)
        self.offset = torch.zeros_like(self.mass)
        self.limit = torch.zeros_like(self.mass)
        self.forces = torch.zeros(env.num_envs, 1, 3, device=env.device)
        self.count = torch.zeros(env.num_envs, 2, dtype=torch.long, device=env.device)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.next_start[ids] = self._env.common_step_counter + torch.empty_like(
            self.mass[ids]).uniform_(1.5, 4.).div_(self.dt).round().long()
        self.start[ids] = -1000

    def __call__(self, env, env_ids, interval_s, duration_s, weight_fraction, anchor_displacement_m,
                 long_probability, long_duration_s, long_weight_fraction, strong_standing_probability,
                 strong_standing_weight_fraction):
        # This global term supplies the world-frame force for the next control tick in each environment.
        tick = env.common_step_counter
        ids = torch.where(tick >= self.next_start)[0]
        random = torch.rand(len(ids), 8, device=env.device)
        def sample(column, limits):
            return limits[0] + random[:, column] * (limits[1] - limits[0])
        self.start[ids] = tick
        self.is_long[ids] = random[:, 6] < long_probability
        duration = torch.where(self.is_long[ids], sample(0, long_duration_s), sample(0, duration_s))
        self.length[ids] = (duration / self.dt).round().long().clamp_min(1)
        self.next_start[ids] = tick + (sample(1, interval_s) / self.dt).round().long()
        self.is_tether[ids] = random[:, 2] < .5
        cmd = env.command_manager.get_command('base_velocity')[ids]
        self.is_strong[ids] = self.is_long[ids] & (cmd == 0.).all(1) & (random[:, 7] < strong_standing_probability)
        self.is_tether[ids] &= ~self.is_strong[ids]
        theta = random[:, 3] * (2 * math.pi)
        # Reserve strong stationary trials for the four body-relative directions with ±12 degree jitter.
        quadrants = 4. * random[:, 3]
        bearing = quadrants.floor() * (math.pi / 2) + (quadrants.frac() - .5) * math.radians(24.)
        heading = self.robot.data.heading_w[ids]
        theta = torch.where(self.is_strong[ids], heading + bearing, theta)
        self.direction[ids] = torch.stack((theta.cos(), theta.sin()), dim=1)
        fraction = torch.where(self.is_long[ids], sample(4, long_weight_fraction), sample(4, weight_fraction))
        fraction = torch.where(self.is_strong[ids], sample(4, strong_standing_weight_fraction), fraction)
        self.limit[ids] = self.weight[ids] * fraction
        self.offset[ids] = sample(5, anchor_displacement_m)
        self.count[ids, self.is_tether[ids].long()] += 1
        data = self.robot.data
        xy = data.root_com_pos_w[:, :2]
        velocity = data.root_com_lin_vel_w[:, :2]
        self.anchor[ids] = xy[ids]
        self.drift[ids] = velocity[ids]
        end = recovery_end(env)
        end[ids] = torch.maximum(end[ids], env.episode_length_buf[ids] + self.length[ids] + round(.65 / self.dt))
        elapsed = (tick - self.start).clamp_min(0)
        active = elapsed < self.length
        progress = (elapsed / self.length).clamp(max=1.)
        # The displaced attachment point travels with the pre-pulse base velocity, so a walking
        # robot is not pulled backwards merely for making its commanded forward progress.
        moving_anchor = self.anchor + self.drift * (elapsed * self.dt)[:, None]
        target = moving_anchor + self.direction * (self.offset * progress.clamp(max=.30) / .30)[:, None]
        spring = self.mass[:, None] * (55. * (target - xy) - 3. * (velocity - self.drift))
        spring *= (self.limit / spring.norm(dim=1).clamp_min(1.e-6)).clamp(max=1.)[:, None]
        force = torch.where(self.is_tether[:, None], spring, self.limit[:, None] * self.direction)
        self.forces[:, 0, :2] = force * active[:, None]
        # The permanent composer caches link orientations until reset. Convert using
        # this tick's base quaternion so long pulls keep their world heading as the base turns.
        local = quat_apply_inverse(data.body_link_quat_w[:, self.body_ids], self.forces)
        self.robot.permanent_wrench_composer.set_forces_and_torques(forces=local, body_ids=self.body_ids)
