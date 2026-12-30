"""Scratch flat locomotion at 0.6 m/s and a fixed 0.5 s gait cycle."""
import json
import torch
from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass
from speed_curriculum import SpeedCommand, SpeedCommandCfg
from speed_rules import CycleMean, MODES


class V9Command(SpeedCommand):
    """Retain balanced directions and slew; expose the final speed from reset zero.

    The inherited sampler uses stage 2 solely to select 0.6. No admission gate
    changes the command range or stops training. Metrics include early failures.
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stage = 2
        self.cycle_mean = CycleMean(self.num_envs, self.device, round(env.cfg.gait.period/env.step_dt))
        assert self.cycle_mean.steps == 25

    def collect(self, env_ids):
        if not self.active:
            return .6
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        ids = ids[self.age[ids] > 0]
        if len(ids):
            failed = self._env.termination_manager.terminated[ids]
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
            report = dict(iteration=step//24, forward_max=.6, gait_period=.5,
                episodes_by_mode=self.episodes.tolist(), failures_by_mode=self.failures.tolist(),
                failure_rate_by_mode=(self.failures/self.episodes.clamp_min(1)).tolist(),
                forward_measured_episodes=self.measured, forward_samples=self.samples,
                cycle_mean_xyz_rmse=(self.error_sum/max(self.samples,1)).sqrt().tolist(),
                instantaneous_xyz_rmse=(self.instant_sum/max(self.instant_samples,1)).sqrt().tolist(),
                tracking_statistic='RMSE of nonoverlapping 0.5 s cycle mean errors',
                command_range_fixed=True, quality_gate_stops_training=False)
            self.last_report = report
            if self.output:
                with (self.output/'v9_metrics.jsonl').open('a') as f:
                    f.write(json.dumps(report)+'\n')
                (self.output/'v9_status.json').write_text(json.dumps(report,indent=2)+'\n')
            print('[V9 METRICS] '+json.dumps(report), flush=True)
            self.last_check_step = step
            self.episodes.zero_(); self.failures.zero_(); self.error_sum.zero_()
            self.instant_sum.zero_(); self.instant_samples = 0
            self.measured = self.samples = 0
        return .6


@configclass
class V9CommandCfg(SpeedCommandCfg):
    class_type: type = V9Command


def collect_metrics(env, env_ids):
    return env.command_manager.get_term('base_velocity').collect(env_ids)


def configure(cfg):
    before = cfg.copy()
    cfg.gait.period = .5
    old = cfg.commands.base_velocity
    new = V9CommandCfg()
    for key, value in vars(old).items():
        if key != 'class_type':
            setattr(new, key, value)
    new.ranges.lin_vel_x = (-.3, .6)
    new.limit_ranges.lin_vel_x = (-.3, .6)
    cfg.commands.base_velocity = new
    cfg.curriculum.lin_vel_cmd_levels = CurriculumTermCfg(func=collect_metrics)
    cfg.curriculum.ang_vel_cmd_levels = None
    normalized = cfg.copy()
    normalized.gait = before.gait
    normalized.commands = before.commands
    normalized.curriculum = before.curriculum
    assert normalized.to_dict() == before.to_dict()
    assert cfg.gait.stance_ratio == .55
    return dict(forward_max=.6, forward_range=[-.3,.6], from_scratch=True,
        fixed_command_range_from_first_iteration=True, speed_curriculum=False,
        full_gait_period_s=.5, same_leg_cycle_hz=2., alternating_steps_per_second=4.,
        stance_ratio=.55, stance_seconds=.275, swing_seconds=.225,
        ideal_step_length_at_target_m=.15, command_slew_limits=[.5,.5,1.5],
        mode_probabilities=dict(zip(MODES,[.3]+[.1]*7)), forward_mode_range=[.57,.6],
        cycle_statistics_steps=25, policy_hz=50,
        rewards_actuators_randomization_symmetry_unchanged=True,
        zero_command_behavior='V8 phase-driven stepping retained',
        quality_gate_stops_training=False)
