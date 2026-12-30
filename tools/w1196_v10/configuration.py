"""V10 replacement: periodic running rewards, random initialization, target 0.6 m/s."""
import json
import math
import torch
from isaaclab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from w1196_v9.configuration import V9Command, V9CommandCfg, configure as configure_v9
from unitree_rl_lab.tasks.locomotion.robots.w1196_v10 import rewards, running_rewards, posture_rewards
from unitree_rl_lab.tasks.locomotion.robots.w1196_v10.running_math import duty_from_command

BINS = ('forward_0.1_0.3', 'forward_0.3_0.5', 'forward_0.5_0.6', 'zero',
        'backward', 'left', 'right', 'turn_left', 'turn_right', 'mixed')
QUALITY = ('vx_error_squared', 'vy_error_squared', 'yaw_rate_error_squared',
           'base_height_m', 'pitch_squared_rad', 'roll_squared_rad',
           'max_abs_foot_yaw_squared_rad', 'stance_knee_over_0.85_fraction',
           'foot_gap_below_0.025_fraction', 'posture_band_violation_fraction',
           'actual_vx_mps', 'command_vx_mps', 'flight_fraction',
           'signed_foot_width_m', 'foot_width_below_0.18_fraction',
           'feet_crossed_fraction', 'foot_projection_overlap_fraction',
           'right_knee_mean_rad', 'left_knee_mean_rad', 'knee_below_0.15_fraction',
           'cycle_hip_difference_rad', 'cycle_knee_difference_rad', 'cycle_ankle_difference_rad')


class V10Command(V9Command):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.forward_bin = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.bin_counts = torch.zeros(10, device=self.device)
        self.bin_sums = torch.zeros(10, len(QUALITY), device=self.device)
        self.bin_episodes = torch.zeros(10, device=self.device)
        self.bin_failures = torch.zeros(10, device=self.device)
        robot = env.scene['robot']
        self.feet = SceneEntityCfg('robot', body_names=['Link_R6', 'Link_L6'], preserve_order=True)
        self.feet.resolve(env.scene)
        self.contact = SceneEntityCfg('contact_forces', body_names=['Link_R6', 'Link_L6'], preserve_order=True)
        self.contact.resolve(env.scene)
        self.knees = [robot.joint_names.index(n) for n in ('joint_R4', 'joint_L4')]

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        self.forward_bin[ids] = torch.randint(0, 3, (len(ids),), device=self.device)
        return super().reset(ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = env_ids[self.mode[env_ids] == 0]
        low = torch.tensor([.1, .3, .5], device=self.device)[self.forward_bin[ids]]
        span = torch.tensor([.2, .2, .1], device=self.device)[self.forward_bin[ids]]
        self.target[ids, 0] = low + span * torch.rand(len(ids), device=self.device)

    def bins(self):
        return torch.where(self.mode == 0, self.forward_bin, self.mode + 2)

    def _update_metrics(self):
        self.age += 1
        actual = rewards.velocity_yaw_frame(self._env)
        error = actual - self.vel_command_b
        self.metrics['error_vel_xy'] += torch.linalg.vector_norm(error[:, :2], dim=-1) / self._env.max_episode_length
        self.metrics['error_vel_yaw'] += error[:, 2].abs() / self._env.max_episode_length
        if not self.active:
            return
        robot = self._env.scene['robot']
        gravity = robot.data.projected_gravity_b
        pitch = torch.asin(gravity[:, 0].clamp(-1., 1.))
        roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
        yaw, gap, width = rewards.foot_geometry(self._env, self.feet)
        stance = rewards.phases(self._env) < duty_from_command(self.vel_command_b)
        deep = ((robot.data.joint_pos[:, self.knees] > .85) & stance).sum(-1) / stance.sum(-1).clamp_min(1)
        cycle_mean,cycle_valid,_ = posture_rewards.cycle_stats(self._env)
        cycle_difference=(cycle_mean[:,:3]-cycle_mean[:,3:]).abs()*cycle_valid[:,None]
        values = torch.cat((error.square(),
            (robot.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2])[:, None],
            pitch.square()[:, None], roll.square()[:, None], yaw.abs().amax(-1).square()[:, None],
            deep[:, None], (gap < .025).float()[:, None],
            (running_rewards.orientation(self._env) > .1).float()[:, None],
            actual[:,0:1], self.vel_command_b[:,0:1],
            running_rewards.flight_fraction(self._env,self.contact)[:,None],
            width[:,None], (width<.18).float()[:,None],
            (width<0.).float()[:,None], (gap<0.).float()[:,None],
            robot.data.joint_pos[:,self.knees],
            (robot.data.joint_pos[:,self.knees]<.15).float().mean(-1,keepdim=True),
            cycle_difference), -1)
        valid = (self.age * self._env.step_dt >= 2.) & ((self.target-self.vel_command_b).abs().amax(-1) < .01)
        b = self.bins()
        self.bin_counts.scatter_add_(0, b, valid.float())
        self.bin_sums.scatter_add_(0, b[:, None].expand(-1, len(QUALITY)), values * valid[:, None])

    def collect(self, env_ids):
        if not self.active:
            return .6
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        failed = self._env.termination_manager.terminated[ids]
        valid = (self.age[ids] > 0) & (failed | (self.age[ids] * self._env.step_dt >= 19.))
        ids, failed = ids[valid], failed[valid]
        b = self.bins()[ids]
        self.bin_episodes += torch.bincount(b, minlength=10)
        self.bin_failures += torch.bincount(b[failed], minlength=10)
        step = self._env.common_step_counter
        if step-self.last_check_step >= 100*24:
            counts = self.bin_counts.tolist();ep = self.bin_episodes.tolist();fails = self.bin_failures.tolist()
            means = (self.bin_sums / self.bin_counts[:, None].clamp_min(1.)).tolist()
            bins = {}
            for i, name in enumerate(BINS):
                quality = dict(zip(QUALITY, means[i])) if counts[i] else None
                if quality is not None:
                    for field in QUALITY[:3]:
                        quality[field.replace('_squared', '_rmse')] = math.sqrt(max(0., quality.pop(field)))
                    for field in QUALITY[4:7]:
                        quality[field.replace('_squared_rad', '_rms_deg')] = math.degrees(math.sqrt(max(0., quality.pop(field))))
                    for field in QUALITY[-6:]:
                        if field.endswith('_rad'):
                            quality[field.removesuffix('_rad')+'_deg']=math.degrees(quality.pop(field))
                bins[name] = dict(episodes=ep[i], failures=fails[i],
                    failure_rate=fails[i]/ep[i] if ep[i] else None,
                    state_samples=counts[i], quality=quality)
            report = dict(iteration=step//24, forward_max=.6, gait_period=.5,
                statistic='per-state RMS after 2 s and command slew settled; episode failures include early falls',
                bins=bins, quality_gate_stops_training=False)
            if self.output:
                with (self.output/'v10_metrics.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
                (self.output/'v10_status.json').write_text(json.dumps(report, indent=2)+'\n')
            print('[V10 METRICS] '+json.dumps(report), flush=True)
            self.last_report=report;self.last_check_step=step
            self.bin_counts.zero_();self.bin_sums.zero_();self.bin_episodes.zero_();self.bin_failures.zero_()
        return .6


@configclass
class V10CommandCfg(V9CommandCfg):
    class_type: type = V10Command


def collect_metrics(env, env_ids):
    return env.command_manager.get_term('base_velocity').collect(env_ids)


def configure(cfg, posture_revision=False):
    contract = configure_v9(cfg)
    before = cfg.copy()
    old = cfg.commands.base_velocity;new = V10CommandCfg()
    for k,v in vars(old).items():
        if k != 'class_type':setattr(new,k,v)
    cfg.commands.base_velocity = new
    cfg.curriculum.lin_vel_cmd_levels = CurriculumTermCfg(func=collect_metrics)
    feet = lambda: SceneEntityCfg('robot', body_names=['Link_R6','Link_L6'], preserve_order=True)
    contact = lambda: SceneEntityCfg('contact_forces', body_names=['Link_R6','Link_L6'], preserve_order=True)
    cfg.gait.stance_ratio=.4
    r = cfg.rewards
    r.track_lin_vel_xy = RewardTermCfg(func=rewards.track_linear, weight=3.)
    r.track_ang_vel_z = RewardTermCfg(func=rewards.track_yaw, weight=1.)
    r.alive.weight=.5
    r.gait=RewardTermCfg(func=running_rewards.gait,weight=1.,params={'sensor_cfg':contact(),'asset_cfg':feet()})
    r.contact_schedule=RewardTermCfg(func=running_rewards.contact_schedule,weight=.5,params={'sensor_cfg':contact()})
    r.base_linear_velocity.weight=-.1
    r.base_angular.weight=-.025
    r.flat_orientation=RewardTermCfg(func=running_rewards.orientation,weight=-.5)
    r.base_height=RewardTermCfg(func=running_rewards.height,weight=-5.)
    r.feet_clearance=RewardTermCfg(func=running_rewards.clearance,weight=.4,params={'asset_cfg':feet()})
    r.feet_x_distance=None  # No penalty on the fore-aft step length needed at 0.6 m/s.
    r.feet_y_distance=RewardTermCfg(func=running_rewards.foot_width,weight=-1.,params={'asset_cfg':feet()})
    r.feet_flat=RewardTermCfg(func=rewards.stance_foot_flat,weight=-.1,params={'asset_cfg':feet()})
    r.foot_heading=RewardTermCfg(func=running_rewards.foot_heading,weight=-.3,params={'asset_cfg':feet()})
    r.foot_gap=RewardTermCfg(func=running_rewards.foot_gap,weight=-1.,params={'asset_cfg':feet()})
    r.action_rate.weight=-.03
    r.action_acc.weight=-.01
    r.joint_vel.weight=-.0005
    if posture_revision:
        r.knee_flexion=RewardTermCfg(func=posture_rewards.knee_flexion,weight=-.6,
            params={'asset_cfg':SceneEntityCfg('robot',joint_names=['joint_R4','joint_L4'],preserve_order=True)})
        r.cycle_symmetry=RewardTermCfg(func=posture_rewards.cycle_symmetry,weight=-.6)
        r.flat_orientation=RewardTermCfg(func=posture_rewards.orientation,weight=-.3)
    assert cfg.gait.period == .5 and cfg.gait.stance_ratio == .4
    assert set(cfg.scene.terrain.terrain_generator.sub_terrains) == {'flat'}
    normalized = cfg.copy()
    normalized.rewards = before.rewards;normalized.commands = before.commands
    normalized.curriculum = before.curriculum;normalized.gait=before.gait
    assert normalized.to_dict() == before.to_dict(), 'Unexpected actuator/event/observation/termination change'
    contract.update(version='v10',variant='running_periodic_scratch',
        foot_separation_revision='all_commands_signed_width_v1',
        foot_separation=dict(min_signed_width_m=.18,min_projected_gap_m=.025,
            width_weight=-1.,gap_weight=-1.,crossed_order_extra_cost=True,
            command_gating=False,phase_gating=False,upper_width_penalty=False,
            constraint_type='soft rewards; no hard collision guarantee'),
        rewards_actuators_randomization_symmetry_unchanged=False,
        actuators_randomization_symmetry_observations_terminations_unchanged=True,
        forward_mode_range=[.1,.6],forward_speed_bins=[[.1,.3],[.3,.5],[.5,.6]],
        forward_bins_equal_probability=True,flight_phase=True,metrics_bins=list(BINS),
        stance_ratio=.4,stance_seconds=.2,swing_seconds=.3,
        high_speed_flight_fraction=.2,each_flight_interval_seconds=.05,
        duty_rule='0.55 at <=0.3 m/s; interpolate to 0.40 at >=0.5 m/s',
        periodic_reward='smooth swing force and stance foot velocity; soft contact schedule',
        periodic_reward_reference='https://arxiv.org/abs/2011.01387',
        reference_adaptation='sigmoid circular phase windows, not exact Von Mises distribution',
        velocity_frame='yaw-only horizontal, angular world z',
        base_height_soft_band_m=[.43,.56],initial_policy_std=.3,
        initialization='random',training_stop_policy='run to configured iteration limit; metrics do not pause')
    if posture_revision:
        contract.update(posture_revision='phase_knee_cycle_symmetry_v1',
            knee_bands_rad={'stance':[.25,.75],'mid_swing':[.70,1.20]},
            knee_weight=-.6,cycle_symmetry_weight=-.6,cycle_steps=25,
            cycle_symmetry='full-cycle hip/knee/ankle pitch means; straight-command gated; command transitions and partial cycles excluded',
            cycle_symmetry_tolerance_rad=.04,orientation_weight=-.3,
            pitch_free_band_degrees=[5.,12.],roll_free_band_degrees=5.,
            posture_constraints='soft; no direct target offsets or deployment corrections')
    return contract
