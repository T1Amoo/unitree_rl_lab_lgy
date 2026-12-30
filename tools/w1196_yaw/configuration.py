"""Explicit switches so old runs and their exports remain reproducible."""
from isaaclab.managers import RewardTermCfg, EventTermCfg, CurriculumTermCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_yaw import runtime


def add_heading_window(cfg):
    cfg.rewards.net_yaw = RewardTermCfg(func=runtime.net_yaw, weight=-.2)
    cfg.events.yaw_history_reset = EventTermCfg(func=runtime.reset_history, mode='reset')
    cfg.curriculum.heading_drift = CurriculumTermCfg(func=runtime.metrics)


def configure(cfg, yaw=False, friction=False):
    result = dict(revision='heading_cycle_friction_v1', yaw_enabled=yaw, friction_enabled=friction)
    if yaw:
        cfg.rewards.track_ang_vel_z.func = runtime.track_yaw
        cfg.rewards.track_ang_vel_z.params = {}
        cfg.rewards.base_yaw.func = runtime.no_yaw_command
        cfg.rewards.base_yaw.params = {}
        add_heading_window(cfg)
        result.update(yaw_quantity='heading derivative of horizontal projected body forward axis',
            net_yaw_window_cycles=2, net_yaw_window_seconds=2*cfg.gait.period,
            net_yaw_weight=-.2, net_yaw_scale_degrees_per_cycle=1., net_yaw_cost_cap=4.,
            no_yaw_command_threshold_rad_s=.001, commanded_turn_integral_subtracted=True,
            partial_reset_and_command_transition_windows_excluded=True)
    if friction:
        cfg.events.joint_friction = EventTermCfg(func=runtime.randomize_friction, mode='reset',
            params={'scale_range':(.8, 1.2)})
        result.update(friction_multiplier=[.8, 1.2], distribution='uniform', sampling='per joint per environment at episode reset',
            nominal='each joint own PACE fitted static/dynamic/viscous values',
            dry_pair='static and dynamic share multiplier', viscous_independent=True,
            within_episode_fixed=True, zero_nominal_stays_zero=True,
            range_is_measured_confidence_interval=False)
    result.update(unchanged=['nominal PACE values','armature','PD','torque-speed curve','command delay design',
        'encoder bias design','contact friction design','actor observation/action interface','gait','command ranges'],
        sim2sim_default='fitted nominal; random friction only for explicit robustness evaluation')
    return result
