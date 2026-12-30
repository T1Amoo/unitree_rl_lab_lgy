"""Match homologous running trajectories half a stride apart on straight forward commands."""
import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg

from w1196_v13.foot_heading import inward_foot_heading
from w1196_v13.step_symmetry_math import PairedStepHistory


WEIGHT = .45


class HalfCycleStepSymmetry(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        period = env.cfg.gait.period
        if abs(env.cfg.gait.fast_forward_period - period) > 1.e-6:
            raise ValueError('Half-cycle step symmetry requires a fixed running clock')
        self.history = PairedStepHistory(env.num_envs, env.device, period, env.step_dt)
        self.joint_names = ['joint_' + side + str(i) for side in 'RL' for i in (3, 6)]
        robot = env.scene['robot']
        self.joint_ids, names = robot.find_joints(self.joint_names, preserve_order=True)
        if list(names) != self.joint_names:
            raise ValueError(f'Unexpected yaw/roll joint order: {names}')
        # Both hip yaw (3) and ankle roll (6) reverse sign across the sagittal plane.
        self.joint_sign = torch.tensor([1., -1.], device=env.device)[None, :, None]

    def reset(self, env_ids=None):
        self.history.reset(env_ids)

    def __call__(self, env, sensor_cfg):
        command = env.command_manager.get_term('base_velocity')
        cmd = command.command
        straight = (cmd[:, 0] >= .20) & (cmd[:, 1].abs() < .05) & (cmd[:, 2].abs() < .10)
        straight &= command.active
        contact = env.scene.sensors[sensor_cfg.name].data
        ids = sensor_cfg.body_ids
        elapsed = contact.current_contact_time[:, ids]
        load = contact.net_forces_w[:, ids, 2]
        landing = ((elapsed > 0.) & (elapsed <= .10) & (contact.last_air_time[:, ids] >= .06)
                   & (load >= .20 * command.weight_N[:, None]))
        joints = env.scene['robot'].data.joint_pos[:, self.joint_ids].reshape(-1, 2, 2)
        angles = torch.cat((inward_foot_heading(env).unsqueeze(-1), joints * self.joint_sign), dim=-1)
        return self.history.update(angles, straight, landing, elapsed)


def configure(cfg, contract):
    cfg.rewards.half_cycle_step_symmetry = RewardTermCfg(
        func=HalfCycleStepSymmetry, weight=WEIGHT,
        params={'sensor_cfg': cfg.rewards.support_transfer.params['sensor_cfg']})
    contract['half_cycle_step_symmetry'] = dict(
        weight=WEIGHT, features=['signed inward foot heading', 'mirrored hip yaw', 'mirrored ankle roll'],
        half_stride_s=cfg.gait.period / 2., trajectory='interpolated past opposite foot in both directions',
        max_touchdown_adjustment_ticks=1., tolerance_deg=3., scale_deg=6.,
        straight_min_vx=.20, max_abs_vy=.05, max_abs_wz=.10, min_air_s=.06,
        min_touch_load_fraction=.20, max_landing_time_s=.10, max_touch_age_cycles=1.35,
        alternating_separation_cycles=[.25, .75])


def verify(env):
    from w1196_v13.step_symmetry_math import check_paired_history
    cfg = env.reward_manager.get_term_cfg('half_cycle_step_symmetry')
    term = cfg.func
    sensor_cfg = cfg.params['sensor_cfg']
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = sensor_cfg.body_ids
    sensor_names = sensor.body_names[ids] if isinstance(ids, slice) else [sensor.body_names[i] for i in ids]
    assert sensor_names == ['Link_R6', 'Link_L6']
    assert term.history.half_delay == 12.5 and cfg.weight == WEIGHT
    assert not term(env, sensor_cfg).any()
    term.reset()
    check_paired_history()
    return dict(foot_order=sensor_names, joints=term.joint_names, half_stride_ticks=term.history.half_delay,
                angular_interpolation=True, turning_and_partial_reset_verified=True,
                stationary_and_synchronous_hops_excluded=True)
