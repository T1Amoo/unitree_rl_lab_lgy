"""Configure the measured-stance and support-slip ablation without altering historical tasks."""
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import LoadedSoleSlip, quiet_measured_pose
from w1196_v12.sole_geometry import read_soles


def configure(env_cfg, aligned_timing=False, quiet_target_change=False, quiet_joint_vel=False, dense_single_support=False):
    rewards = env_cfg.rewards
    rewards.feet_air_time.params['command_fraction'] = .1
    if dense_single_support:
        rewards.feet_air_time.params['recovered_only'] = True
    if quiet_target_change:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import QuietTargetChange
        rewards.quiet_target_change = RewardTermCfg(func=QuietTargetChange, weight=-.5, params=dict(
            stop_buffer_s=.4, ramp_s=.3, deadband_deg=2., scale_deg=10.))
    if quiet_joint_vel:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import quiet_joint_velocity
        rewards.quiet_joint_vel = RewardTermCfg(func=quiet_joint_velocity, weight=-.0125,
                                                params=dict(stop_buffer_s=.4, ramp_s=.3))
    if aligned_timing:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import MeasuredStepTiming
        rewards.feet_air_time.func = MeasuredStepTiming
        rewards.feet_air_time.params.update(stance_s=.34, swing_s=.26, band_s=.04, shoulder_s=.06, contact_n=5.)
    endpoints, radii = read_soles(env_cfg.scene.robot.spawn.usd_path)
    feet = ['Link_R6', 'Link_L6']
    rewards.loaded_sole_slip = RewardTermCfg(func=LoadedSoleSlip, weight=-1., params=dict(
        asset_cfg=SceneEntityCfg('robot', body_names=feet, preserve_order=True),
        sensor_cfg=SceneEntityCfg('contact_forces', body_names=feet, preserve_order=True),
        endpoints=endpoints, radii=radii, contact_band_m=.002, deadband_m_s=.02))
    rewards.quiet_default_target = None
    rewards.quiet_measured_pose = RewardTermCfg(func=quiet_measured_pose, weight=1., params=dict(
        width_deg=8., stop_buffer_s=.4, ramp_s=.3, speed_scale_rad_s=1., speed_weight=.2))
