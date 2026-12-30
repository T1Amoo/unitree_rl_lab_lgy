"""Opt-in flat speed continuation. No changes to reward, gait or actuator model.

Metrics use completed episodes (including early failures), and only the current
stage. Direction modes are assigned per episode; targets resample every 10 s.
"""
import json
from pathlib import Path
import torch
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp.commands import UniformLevelVelocityCommandCfg
from speed_rules import LEVELS, MODES, admitted, CycleMean


class SpeedCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.target = torch.zeros_like(self.vel_command_b)
        self.mode = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.episode_stage = torch.full_like(self.mode, -1)
        self.age = torch.zeros_like(self.mode)
        self.sample_count = torch.zeros_like(self.mode)
        self.squared_error = torch.zeros_like(self.vel_command_b)
        self.instant_error = torch.zeros_like(self.vel_command_b)
        self.instant_count = torch.zeros_like(self.mode)
        self.cycle_mean = CycleMean(self.num_envs,self.device,round(.6/env.step_dt))
        self.stage = 0
        self.start_step = self.stage_start_step = self.last_check_step = 0
        self.pass_streak = 0
        self.active = False
        self.output = None
        self.episodes = torch.zeros(8, device=self.device)
        self.failures = torch.zeros_like(self.episodes)
        self.error_sum = torch.zeros(3, device=self.device)
        self.instant_sum = torch.zeros_like(self.error_sum)
        self.instant_samples = 0
        self.measured = 0
        self.samples = 0
        self.last_report = None
        self.increment = torch.tensor([.5, .5, 1.5], device=self.device) * env.step_dt

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        # Curriculum manager already consumed the previous episode, before scene reset.
        u = torch.rand(len(ids), device=self.device)
        self.mode[ids] = torch.bucketize(u, torch.tensor([.3,.4,.5,.6,.7,.8,.9], device=self.device))
        self.episode_stage[ids] = self.stage
        self.age[ids] = 0
        self.sample_count[ids] = 0
        self.squared_error[ids] = 0
        self.instant_error[ids] = 0
        self.instant_count[ids] = 0
        self.cycle_mean.reset(ids)
        self.vel_command_b[ids] = 0
        return super().reset(ids)

    def _resample_command(self, env_ids):
        ids = env_ids
        previous = self.vel_command_b[ids].clone()
        super()._resample_command(ids)
        target = self.vel_command_b[ids].clone()
        mode = self.mode[ids]
        r = torch.rand(len(ids), device=self.device)
        for index in range(7):
            m = mode == index
            target[m] = 0
            if index == 0:
                target[m, 0] = LEVELS[self.stage] - .03 + .03*r[m]
            elif index == 2:
                target[m, 0] = -.1 - .2*r[m]
            elif index in (3,4):
                target[m, 1] = (1 if index == 3 else -1)*(.1+.2*r[m])
            elif index in (5,6):
                target[m, 2] = (1 if index == 5 else -1)*(.3+.7*r[m])
        self.is_standing_env[ids] = mode == 1
        self.target[ids] = target
        self.vel_command_b[ids] = previous

    def _update_command(self):
        self.vel_command_b += (self.target-self.vel_command_b).clamp(-self.increment, self.increment)

    def _update_metrics(self):
        super()._update_metrics()
        self.age += 1
        # Exclude the initial acceleration and any not-yet-settled target change.
        mask = ((self.mode == 0) & (self.age*self._env.step_dt >= 2.)
                & ((self.target-self.vel_command_b).abs().amax(-1) < .01))
        actual = torch.cat((self.robot.data.root_lin_vel_b[:, :2],
                            self.robot.data.root_ang_vel_b[:, 2:3]), dim=-1)
        error = actual-self.vel_command_b
        self.instant_error += error.square()*mask[:,None]
        self.instant_count += mask
        mean, ready = self.cycle_mean.update(error,mask)
        self.squared_error += mean.square()*ready[:,None]*self.cycle_mean.steps
        self.sample_count += ready*self.cycle_mean.steps

    def collect(self, env_ids):
        if not self.active:
            return LEVELS[self.stage]
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ids = ids[(self.age[ids] > 0) & (self.episode_stage[ids] == self.stage)]
        if len(ids):
            failed = self._env.termination_manager.terminated[ids]
            # Ignore successful artificially shortened first episodes, never early falls.
            valid = failed | (self.age[ids]*self._env.step_dt >= 19.)
            ids, failed = ids[valid], failed[valid]
            self.episodes += torch.bincount(self.mode[ids], minlength=8)
            self.failures += torch.bincount(self.mode[ids][failed], minlength=8)
            fwd = ids[(self.mode[ids] == 0) & (self.sample_count[ids] >= 100)]
            self.measured += len(fwd)
            self.samples += int(self.sample_count[fwd].sum())
            self.error_sum += self.squared_error[fwd].sum(0)
            self.instant_sum += self.instant_error[fwd].sum(0)
            self.instant_samples += int(self.instant_count[fwd].sum())
        step = self._env.common_step_counter
        if step-self.last_check_step >= 100*24:
            self.last_check_step = step
            rates = (self.failures/self.episodes.clamp_min(1)).tolist()
            rmse = (self.error_sum/max(self.samples,1)).sqrt().tolist()
            report = dict(global_iteration=step//24, stage=self.stage, forward_max=LEVELS[self.stage],
                stage_updates=(step-self.stage_start_step)//24, episodes_by_mode=self.episodes.tolist(),
                failure_rate_by_mode=rates, forward_measured_episodes=self.measured,
                forward_samples=self.samples, forward_vx_rmse=rmse[0],
                forward_vy_rmse=rmse[1], forward_yaw_rmse=rmse[2],
                tracking_statistic='RMSE of nonoverlapping 0.6 s gait-cycle mean errors',
                instantaneous_xyz_rmse=(self.instant_sum/max(self.instant_samples,1)).sqrt().tolist())
            passed = admitted(report)
            self.pass_streak = self.pass_streak+1 if passed else 0
            report.update(passed=passed, consecutive_passes=self.pass_streak)
            # Each gate window is disjoint. Require three consecutive passing windows.
            advance = self.pass_streak >= 3 and self.stage < len(LEVELS)-1
            report['advanced'] = advance
            if advance:
                self.stage += 1
                self.stage_start_step = step
                self.pass_streak = 0
                self.cfg.ranges.lin_vel_x = (-.3, LEVELS[self.stage])
            report['next_forward_max'] = LEVELS[self.stage]
            self.last_report = report
            if self.output:
                with (self.output/'speed_curriculum.jsonl').open('a') as f:
                    f.write(json.dumps(report)+'\n')
                (self.output/'speed_status.json').write_text(json.dumps(report,indent=2)+'\n')
            print('[SPEED CURRICULUM] '+json.dumps(report), flush=True)
            self.episodes.zero_();self.failures.zero_();self.error_sum.zero_()
            self.instant_sum.zero_();self.instant_samples=0
            self.measured = self.samples = 0
        return LEVELS[self.stage]

    def activate(self, output):
        self.output = Path(output)
        self.start_step = self.stage_start_step = self.last_check_step = self._env.common_step_counter
        self.active = True

    def state(self):
        return dict(stage=self.stage, forward_max=LEVELS[self.stage], stage_start_step=self.stage_start_step,
                    start_step=self.start_step, last_report=self.last_report)


@configclass
class SpeedCommandCfg(UniformLevelVelocityCommandCfg):
    class_type: type = SpeedCommand


def forward_curriculum(env, env_ids):
    return env.command_manager.get_term('base_velocity').collect(env_ids)


def configure(cfg):
    before = cfg.copy()
    cmd = cfg.commands.base_velocity
    new = SpeedCommandCfg()
    for key, value in vars(cmd).items():
        if key != 'class_type':
            setattr(new,key,value)
    new.ranges.lin_vel_x = (-.3,.5)
    new.limit_ranges.lin_vel_x = (-.3,.6)
    cfg.commands.base_velocity = new
    cfg.curriculum.lin_vel_cmd_levels = CurriculumTermCfg(func=forward_curriculum)
    cfg.curriculum.ang_vel_cmd_levels = None
    normalized = cfg.copy()
    normalized.commands = before.commands
    normalized.curriculum = before.curriculum
    assert normalized.to_dict() == before.to_dict()
    assert cfg.gait.period == .6
    return dict(levels=list(LEVELS), min_updates_per_stage=1000, check_every_updates=100,
        consecutive_passes_required=3, max_failure_rate_per_mode=.02,
        forward_rmse_limits_mps_mps_radps=[.10,.08,.25], min_episodes_per_mode=100,
        tracking_statistic='RMSE of nonoverlapping 0.6 s gait-cycle mean errors',
        min_forward_episodes=256, min_measured_forward_episodes=128,
        mode_probabilities=dict(zip(MODES,[.3]+[.1]*7)),
        command_slew_limits=[.5,.5,1.5], full_gait_period_s=.6,
        reward_actuator_randomization_symmetry_unchanged=True,
        curriculum_checks_are_training_metrics_not_hardware_acceptance=True)
