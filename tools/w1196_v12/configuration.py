"""V12 command clock, training configuration and USD sole geometry."""
from .sole_geometry import read_soles
import torch
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse
from unitree_rl_lab.tasks.locomotion.robots.w1196_v12 import rewards
from w1196_v10.transitions import TransitionCommand, PHASES, PROFILES

NEAR_FOOT_MARGIN_M = .10

class RunningCommand(TransitionCommand):
    metrics_prefix = 'v12'

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.anchor_phase = self.target.new_zeros(self.num_envs)
        self.anchor_step = torch.zeros_like(self.age)
        self.foot_ids, _ = env.scene['robot'].find_bodies(['Link_R6','Link_L6'], preserve_order=True)
        self.endpoints = self.target.new_tensor(env.cfg.gait.sole_endpoints)
        self.radii = self.target.new_tensor(env.cfg.gait.sole_radii)
        self.sole_step = -1
        self.min_gap = torch.full_like(self.counts, torch.inf)
        self.near_foot_margin = env.cfg.rewards.foot_gap.params['margin']
        self.clearance_counts = self.counts.new_zeros(len(self.counts), 11)
        if env.cfg.rewards.feet_clearance.func is rewards.swing_clearance:
            self.weight_N = self.target.new_zeros(self.num_envs)
            self.swing_pass = self.counts.new_zeros(len(self.counts), 2)

    def record_clearance(self, indices, gap, width):
        height = self.sole_height()
        near = (height[:, 0] - height[:, 1]).abs() <= rewards.NEAR_HEIGHT_DELTA_M
        self.min_gap.scatter_reduce_(0, indices, gap.masked_fill(~near, torch.inf), reduce='amin')
        phase = rewards.base.phases(self._env)
        duty = rewards.duty_from_command(self.command)
        swing = (phase - duty) / (1. - duty)
        mid = (swing >= .35) & (swing <= .65)
        values = torch.cat((torch.stack((near, near & (gap < self.near_foot_margin),
                                        near & (gap < .045), near & (gap < .12), near & (gap < 0.),
                                        width < .18, width < 0.), 1), mid, height * mid), 1)
        self.clearance_counts.scatter_add_(0, indices[:,None].expand_as(values), values)
        if hasattr(self, 'swing_pass'):
            sensor_cfg = self._env.reward_manager.get_term_cfg('feet_clearance').params['sensor_cfg']
            air = self._env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
            peak = rewards.swing_peak(self.command)
            qualified = mid & (height >= .9 * peak) & (air >= .060)
            self.swing_pass.scatter_add_(0, indices[:,None].expand_as(qualified), qualified.to(height.dtype))

    def clearance_report(self):
        report = {}
        for i, (row, minimum, samples) in enumerate(zip(self.clearance_counts.tolist(), self.min_gap.tolist(), self.counts.tolist())):
            if not samples:
                continue
            near, below_margin, below_45mm, below_120mm, overlap, below_width, crossed, right, left, rh, lh = row
            key = PROFILES[i//len(PHASES)] + '/' + PHASES[i%len(PHASES)]
            report[key] = dict(near_samples=int(near), minimum_near_gap_m=minimum if near else None,
                near_gap_below_margin_fraction=below_margin/near if near else None,
                near_gap_below_45mm_fraction=below_45mm/near if near else None,
                near_gap_below_120mm_fraction=below_120mm/near if near else None,
                near_overlap_fraction=overlap/near if near else None,
                width_below_18cm_fraction=below_width/samples, crossed_fraction=crossed/samples,
                mid_swing_samples_RL=[int(right),int(left)],
                mid_swing_mean_sole_height_m_RL=[rh/right if right else None, lh/left if left else None])
            if hasattr(self, 'swing_pass'):
                passed = self.swing_pass[i].tolist()
                report[key]['mid_swing_90pct_height_and_60ms_unloaded_fraction_RL'] = [
                    p/n if n else None for p,n in zip(passed,(right,left))]
        if hasattr(self, 'swing_pass'):
            self.swing_pass.zero_()
        self.clearance_counts.zero_()
        self.min_gap.fill_(torch.inf)
        return {'near_foot_margin_m': self.near_foot_margin, 'foot_clearance_by_stage': report}

    def current_period(self):
        return self._env.cfg.gait.period + (self._env.cfg.gait.fast_forward_period - self._env.cfg.gait.period) * rewards.forward_weight(self.command)

    def gait_phase(self):
        elapsed = self._env.episode_length_buf - self.anchor_step
        return (self.anchor_phase + elapsed * self._env.step_dt / self.current_period()).remainder(1.)

    def _update_command(self):
        self.anchor_phase.copy_(self.gait_phase())
        self.anchor_step.copy_(self._env.episode_length_buf)
        super()._update_command()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.anchor_phase[ids] = 0.
        self.anchor_step[ids] = 0
        self.sole_step = -1
        if hasattr(self, 'weight_N'):
            # The reset event changes base mass before command_manager.reset.
            mass = self._env.scene['robot'].root_physx_view.get_masses().to(self.device)
            self.weight_N[ids] = mass[ids].sum(-1) * abs(self._env.cfg.sim.gravity[2])
        return super().reset(env_ids)

    def sole_height(self):
        env = self._env
        if self.sole_step != env.common_step_counter:
            data = env.scene['robot'].data
            quaternion = data.body_link_quat_w[:,self.foot_ids]
            up = torch.zeros_like(quaternion[:,:,:3])
            up[:,:,2] = 1.
            local_up = quat_apply_inverse(quaternion, up)
            lowest = ((local_up[:,:,None,:] * self.endpoints).sum(-1) - self.radii).amin(-1)
            self.height = data.body_link_pos_w[:,self.foot_ids,2] + lowest - env.scene.env_origins[:,None,2]
            self.sole_step = env.common_step_counter
        return self.height

def configure(cfg, contract, step_transfer=False, fixed_period=False):
    base_period = cfg.gait.period
    fast_period = base_period if fixed_period else .58
    cfg.gait.fast_forward_period = fast_period
    policy_dt = cfg.sim.dt * cfg.decimation
    cycle_steps = [round(base_period / policy_dt), round(fast_period / policy_dt)]
    cfg.gait.sole_endpoints, cfg.gait.sole_radii = read_soles(cfg.scene.robot.spawn.usd_path)
    cfg.commands.base_velocity.class_type = RunningCommand
    feet = SceneEntityCfg('robot', body_names=['Link_R6','Link_L6'], preserve_order=True)
    cfg.rewards.foot_gap.func = rewards.foot_gap
    cfg.rewards.foot_gap.params = dict(asset_cfg=feet, margin=NEAR_FOOT_MARGIN_M)
    cfg.rewards.feet_clearance.func = rewards.clearance
    cfg.rewards.feet_clearance.params = dict(asset_cfg=feet, target=.035)
    cfg.rewards.flat_orientation.func = rewards.orientation
    contract.update(version='v12',variant='flat_running_sole_clearance', 
        gait_clock=dict(base_period_s=base_period, fast_forward_period_s=fast_period, forward_range_mps=[.30,.60],
                        side_fade_mps=[.1,.3], yaw_fade_radps=[.2,.6]),
        sole_clearance_target_m=.035,sole_geometry='six USD collision capsules per foot',
        stance_seconds=round(.4*fast_period, 6),swing_seconds=round(.6*fast_period, 6),each_flight_interval_seconds=round(.1*fast_period, 6),
        full_gait_period_s=fast_period,same_leg_cycle_hz=1/fast_period,alternating_steps_per_second=2/fast_period,
        high_speed_target_step_m=.6*fast_period/2,steady_pitch='0 to +6 deg straight fast cruise; original acceleration reference when braking',
        symmetry_window_steps=cycle_steps,net_yaw_window_s=[2*base_period,2*fast_period])
    contract.update(ideal_step_length_at_target_m=.6*fast_period/2,cycle_statistics_steps=cycle_steps,
                    foot_separation_revision='near_height_sole_edge_all_commands')
    contract.pop('roll_free_band_degrees',None)
    contract.pop('cycle_steps', None)
    contract['foot_separation'].update(full_margin_height_delta_m=rewards.NEAR_HEIGHT_DELTA_M,
        base_margin_height_delta_m=rewards.SEPARATED_HEIGHT_DELTA_M,near_equal_height_margin_m=NEAR_FOOT_MARGIN_M,
        gap_error_scale_m=rewards.GAP_ERROR_SCALE_M,min_projected_gap_m=rewards.SEPARATED_MARGIN_M)
    if step_transfer:
        sensor = cfg.rewards.contact_schedule.params['sensor_cfg']
        cfg.scene.transition_foot_forces.track_air_time = True
        cfg.scene.transition_foot_forces.force_threshold = 5.
        cfg.rewards.feet_clearance = RewardTermCfg(func=rewards.swing_clearance, weight=1., params={'sensor_cfg': sensor})
        cfg.rewards.support_transfer = RewardTermCfg(func=rewards.support_transfer, weight=.6, params={'sensor_cfg': sensor})
        contract.pop('sole_clearance_target_m')
        contract.update(variant='flat_running_step_transfer', sole_peak_m_at_0_03_06_mps=[.035,.045,.055],
                        continuous_unloaded_s=.060, unloaded_force_threshold_N=5.,
                        support_load='straight forward single support; current randomized body weight; saturate each 5 ms',
                        swing_weight=1., support_load_weight=.6)

def verify_running(env):
    from isaaclab.utils.math import quat_apply
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp.gait import get_phase
    term = env.command_manager.get_term('base_velocity')
    assert isinstance(term, RunningCommand) and not term.active
    commands = term.command.new_tensor([[0,0,0],[.6,0,0],[-.3,0,0],[0,.3,0],
                                        [0,0,1],[.45,0,0],[.6,.3,0],[.6,0,.6]])
    n = len(commands)
    original_step = env.episode_length_buf.clone()
    try:
        term.vel_command_b[:n] = commands
        periods = term.current_period()[:n].clone()
        fast = env.cfg.gait.fast_forward_period
        torch.testing.assert_close(periods, periods.new_tensor([.5,fast,.5,.5,.5,(.5+fast)/2,.5,.5]))
        term.anchor_phase.zero_()
        term.anchor_step.copy_(original_step)
        env.episode_length_buf += 3
        expected = 3*env.step_dt/periods
        torch.testing.assert_close(get_phase(env)[:n,0],expected)
        term._update_command()
        torch.testing.assert_close(get_phase(env)[:n,0],expected)
        term.vel_command_b[:n] = 0.
        env.episode_length_buf += 1
        torch.testing.assert_close(term.gait_phase()[:n],expected + env.step_dt/.5)

        geom = env.scene['robot'].data
        rotation = geom.body_link_quat_w[:,term.foot_ids,None,:].expand(-1,-1,12,-1)
        ends_w = quat_apply(rotation, term.endpoints[None].expand(env.num_envs,-1,-1,-1))
        expected_z = geom.body_link_pos_w[:,term.foot_ids,2] - env.scene.env_origins[:,None,2] + (ends_w[...,2]-term.radii).amin(2)
        torch.testing.assert_close(term.sole_height(), expected_z, atol=2.e-6, rtol=0)
        for name in ('foot_gap','feet_clearance','flat_orientation'):
            cfg = env.reward_manager.get_term_cfg(name)
            result = cfg.func(env, **cfg.params)
            assert result.shape == (env.num_envs,) and torch.isfinite(result).all()
        margin = env.reward_manager.get_term_cfg('foot_gap').params['margin']
        assert margin == term.near_foot_margin == .10
        gap = periods.new_tensor([.1618,.10,.099,.09,.075,.05,.03,.06,.03])
        h = periods.new_tensor([0.,0.,0.,.02,-.02,0.,.05,.035,-.06])
        cost = rewards.gap_cost(gap,h,margin)
        torch.testing.assert_close(cost, cost.new_tensor([0.,0.,.0016,.16,1.,4.,0.,.01,0.]),atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(cost, rewards.gap_cost(gap,-h,margin))
        transfer_checks = {}
        if hasattr(term,'weight_N'):
            sensor_cfg = env.reward_manager.get_term_cfg('support_transfer')
            assert torch.isfinite(sensor_cfg.func(env, **sensor_cfg.params)).all()
            assert torch.all(term.weight_N > 0)
            cmd = periods.new_tensor([[0.,0.,0.],[.3,0.,0.],[.6,0.,0.]])
            targets = rewards.swing_peak(cmd)
            torch.testing.assert_close(targets[:,0], periods.new_tensor([.035,.045,.055]))
            duty = rewards.duty_from_command(cmd)
            phase = torch.cat(((1.+duty)/2., duty/2.),dim=1)
            height = torch.cat((targets,torch.zeros_like(targets)),dim=1)
            air = torch.full_like(height,.060)
            good = rewards.swing_quality(phase,duty,cmd,height,air)
            torch.testing.assert_close(good,torch.zeros_like(good),atol=1.e-6,rtol=0)
            assert (good > rewards.swing_quality(phase,duty,cmd,height.flip((1,)),air)).all()
            assert (good > rewards.swing_quality(phase,duty,cmd,height,air/3.)).all()
            load = height.new_zeros(3,4,2,3)
            load[:,:,1,2] = 100.
            weight = torch.full_like(cmd[:,0],100.)
            score = rewards.single_support_load(phase,duty,load,weight,cmd)
            torch.testing.assert_close(score,periods.new_tensor([0.,1.,1.]))
            torch.testing.assert_close(score,rewards.single_support_load(phase.flip((1,)),duty,load.flip((2,)),weight,cmd))
            assert (rewards.single_support_load(phase,duty,2*load,weight,cmd)==score).all()
            assert not rewards.single_support_load(phase,duty,load+load.flip((2,)),weight,cmd).any()
            assert not rewards.single_support_load(torch.ones_like(phase)*.8,duty,load,weight,cmd).any()
            assert not rewards.single_support_load(phase,duty,load,weight,-cmd).any()
            transfer_checks = dict(clearance_speed_targets_m=targets[:,0].tolist(),
                correct_leg_and_continuous_unload_verified=True, normalized_single_support_and_impact_cap_verified=True)
        return dict(passed=True, period_probes_s=periods.tolist(), phase_continuity_on_command_change=True,
                    sole_capsules_per_foot=6, sole_height_verified_against_world_endpoints=True,
                    all_three_rewards_finite=True, tested_near_and_separated_feet=True,
                    gap_probes=dict(margin_m=margin,gap_m=gap.tolist(),height_delta_m=h.tolist(),cost=cost.tolist()),
                    **transfer_checks)
    finally:
        env.episode_length_buf.copy_(original_step)
        env.reset()
