"""Episode command sequences for the 0.6 m/s V10 running task."""
import json
import math

import torch
from isaaclab.managers import RewardTermCfg, SceneEntityCfg

from unitree_rl_lab.tasks.locomotion.robots.w1196_v10 import rewards, transition_rewards
from .configuration import V10Command

PROFILES = ('full_stop', 'full_partial_stop', 'low_mid_stop', 'zero', 'backward_stop',
            'left', 'right', 'turn_left', 'turn_right', 'mixed')
PROBABILITIES = (.20, .10, .15, *([.55/7] * 7))
PHASES = ('prepare', 'accelerate', 'cruise', 'reduce', 'low_hold', 'brake', 'recover', 'other')
FIELDS = ('vx', 'command_vx', 'vx_squared_error', 'pitch_rad', 'pitch_squared_rad',
          'roll_squared_rad', 'tilt_rate_squared', 'toe_opening_abs_rad', 'signed_width_m',
          'sole_gap_m', 'flight_substep_fraction', 'right_vertical_impulse_Ns_per_step',
          'left_vertical_impulse_Ns_per_step', 'right_peak_vertical_N', 'left_peak_vertical_N',
          'right_contact_slip_mps_sum', 'left_contact_slip_mps_sum',
          'right_contact_fraction', 'left_contact_fraction',
          'lateral_acc_squared', 'roll_acc_squared', 'pitch_acc_squared')


class TransitionCommand(V10Command):
    metrics_prefix = "v10"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.profile = torch.zeros_like(self.mode)
        self.phase = torch.full_like(self.mode, 7)
        self.command_bounds = self.target.new_tensor(PROBABILITIES).cumsum(0)[:-1]
        self.timings = self.target.new_zeros(self.num_envs, 5)
        self.peak = torch.zeros_like(self.age, dtype=torch.float)
        self.partial = torch.zeros_like(self.peak)
        self.longitudinal_accel = torch.zeros_like(self.peak)
        self.recovering = torch.zeros_like(self.mode, dtype=torch.bool)
        self.scripted = self.recovering.clone()
        self.previous_vel = torch.zeros_like(self.target)
        self.previous_valid = self.recovering.clone()
        self.contact_active = self.target.new_zeros(self.num_envs, 2, dtype=torch.bool)
        self.seen_air = torch.zeros_like(self.contact_active)
        self.stance_impulse = self.target.new_zeros(self.num_envs, 2)
        self.counts = self.target.new_zeros(len(PROFILES)*len(PHASES))
        self.values = self.target.new_zeros(len(self.counts), len(FIELDS)+4)
        self.phase_ends = self.target.new_zeros(len(self.counts))
        self.phase_fails = torch.zeros_like(self.phase_ends)
        self.profile_counts = self.target.new_zeros(len(PROFILES))
        self.phase_pitch_max = torch.zeros_like(self.counts)
        self.stop_events = self.target.new_zeros(3)
        self.brake_axis = self.target.new_zeros(self.num_envs, 2)
        self.brake_xy = torch.zeros_like(self.brake_axis)
        self.zero_xy = torch.zeros_like(self.brake_xy)
        self.brake_observed = self.recovering.clone()
        self.recovery_ticks = torch.zeros_like(self.age)

    def activate(self, output):
        super().activate(output)
        self.profile_counts += torch.bincount(self.profile,minlength=len(PROFILES))

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        u = torch.rand((len(ids), 7), device=self.device)
        p = torch.bucketize(u[:, 0].contiguous(), self.command_bounds)
        self.profile[ids] = p
        self.scripted[ids] = (p < 3) | (p == 4)
        low = torch.where(u[:, 1] < .5, .3, .1+.4*u[:, 2])
        self.peak[ids] = torch.where(p==4, -.1-.2*u[:, 2], torch.where(p==2, low, .6))
        self.partial[ids] = torch.where(u[:, 2] < .5, .1, .3)
        accel = self.peak[ids].abs() / .5
        reduce = (self.peak[ids] - self.partial[ids]).abs() / .5
        launch = 1.5 + 1.5*u[:, 3]
        release = launch + accel + 2.5 + 2.5*u[:, 4]
        stop = torch.where(p==1, release + reduce + 1.5 + 1.5*u[:, 5], release)
        final_ramp = torch.where(p==1, self.partial[ids], self.peak[ids].abs()) / .5
        period = stop + final_ramp + 2.0 + u[:, 6]
        self.timings[ids] = torch.stack((launch, release, stop, period, final_ramp), dim=1)
        self.phase[ids] = torch.where(self.scripted[ids], 0, 7)
        self.recovering[ids] = False
        self.longitudinal_accel[ids] = 0
        self.previous_valid[ids] = False
        self.contact_active[ids] = False
        self.seen_air[ids] = False
        self.stance_impulse[ids] = 0
        self.brake_observed[ids] = False
        self.recovery_ticks[ids] = 0
        if self.active:
            self.profile_counts += torch.bincount(p, minlength=len(PROFILES))
        return super().reset(ids)

    def _resample_command(self, ids):
        self.mode[ids] = (self.profile[ids]-2).clamp(min=0)
        super()._resample_command(ids)
        # The scripted target is calculated each tick. Reset must expose a zero first target.
        self.target[ids] = torch.where(self.scripted[ids,None], 0., self.target[ids])

    def _update_command(self):
        launch, release, stop, period, _ = self.timings.unbind(1)
        t = torch.remainder(self.age * self._env.step_dt, period.clamp_min(self._env.step_dt))
        high = (t >= launch) & (t < release)
        partial = (t >= release) & (t < stop)
        target_x = torch.where(high, self.peak, torch.where(partial, self.partial, 0.))
        self.target[:, 0] = torch.where(self.scripted, target_x, self.target[:, 0])
        old = self.vel_command_b[:, 0].clone()
        super()._update_command()
        self.longitudinal_accel = (self.vel_command_b[:, 0] - old) / self._env.step_dt
        ramp = self.longitudinal_accel.abs() > .001
        phase = torch.where(t < launch, 0, torch.where(high, torch.where(ramp, 1, 2),
                      torch.where(partial, torch.where(ramp, 3, 4), torch.where(ramp, 5, 6))))
        self.phase = torch.where(self.scripted, phase, 7)
        self.recovering = self.phase == 6

    def _update_metrics(self):
        self.age += 1
        actual = rewards.velocity_yaw_frame(self._env)
        error = actual-self.command
        self.metrics['error_vel_xy'] += error[:, :2].norm(dim=1)/self._env.max_episode_length
        self.metrics['error_vel_yaw'] += error[:, 2].abs()/self._env.max_episode_length

    def record_step(self, forces, speeds):
        if not self.active:
            return
        env = self._env
        robot = env.scene['robot'].data
        g = robot.projected_gravity_b
        pitch = g[:, 0].clamp(-1.,1.).asin()
        roll = torch.atan2(-g[:, 1], -g[:, 2])
        actual = rewards.velocity_yaw_frame(env)
        yaw, gap, width = rewards.foot_geometry(env, self.feet)
        opening = yaw[:, 1]-yaw[:, 0]
        fz = forces[:, :, :, 2].clamp_min(0)
        contact = fz > 5.
        slip = (speeds*contact).mean(1)
        # Compare velocities in a consistent frame for each reported derivative.
        vel = torch.cat((actual[:, 1:2], robot.root_ang_vel_b[:, :2]), dim=1)
        acc = (vel-self.previous_vel)/env.step_dt
        acc = torch.where(self.previous_valid[:,None], acc, 0.)
        self.previous_vel.copy_(vel)
        self.previous_valid.fill_(True)
        completed = torch.zeros_like(self.stance_impulse)
        completed_count = torch.zeros_like(completed)
        for j in reversed(range(env.cfg.decimation)):
            c = contact[:, j]
            end = self.contact_active & ~c & self.seen_air
            completed += self.stance_impulse * end
            completed_count += end
            self.seen_air |= ~c
            self.stance_impulse = torch.where(c, self.stance_impulse + fz[:, j]*env.physics_dt, 0.)
            self.contact_active = c
        impulse = fz.sum(1)*env.physics_dt
        peak = fz.amax(1)
        fraction = contact.float().mean(1)
        observation = torch.cat((torch.stack((actual[:,0], self.command[:,0],
            (actual[:,0]-self.command[:,0]).square(), pitch, pitch.square(), roll.square(),
            robot.root_ang_vel_b[:,:2].square().sum(1),
            torch.atan2(opening.sin(),opening.cos()).abs(),width,gap,
            (~contact.any(-1)).float().mean(1)),1), impulse, peak, slip, fraction,
            acc.square(), completed, completed_count),1)
        idx = self.profile*len(PHASES)+self.phase
        self.counts.scatter_add_(0,idx,torch.ones_like(pitch))
        self.values.scatter_add_(0,idx[:,None].expand_as(observation),observation)
        self.phase_pitch_max.scatter_reduce_(0,idx,pitch.abs(),reduce='amax')
        self.record_clearance(idx, gap, width)
        self._measure_stop(robot)

    def record_clearance(self, indices, gap, width):
        pass

    def clearance_report(self):
        return {}

    def _measure_stop(self, robot):
        xy = robot.root_pos_w[:, :2]
        new_brake = (self.phase==5) & ~self.brake_observed
        yaw = robot.heading_w
        axis = torch.stack((yaw.cos(),yaw.sin()),1) * self.peak.sign()[:,None]
        self.brake_xy = torch.where(new_brake[:,None],xy,self.brake_xy)
        self.brake_axis = torch.where(new_brake[:,None],axis,self.brake_axis)
        self.brake_observed |= new_brake
        first = self.recovering & (self.recovery_ticks==0) & self.brake_observed
        self.zero_xy = torch.where(first[:,None],xy,self.zero_xy)
        self.recovery_ticks = torch.where(self.recovering,self.recovery_ticks+1,0)
        done = self.brake_observed & (self.recovery_ticks==1+round(1./self._env.step_dt))
        stop = ((self.zero_xy-self.brake_xy)*self.brake_axis).sum(1)
        after = ((xy-self.zero_xy)*self.brake_axis).sum(1)
        # Forward stops only, excluding backward movement and interrupted recoveries.
        take = done & (self.peak>0)
        self.stop_events += torch.stack((take.sum(),(stop*take).sum(),(after*take).sum()))
        self.brake_observed &= ~done

    def collect(self, env_ids):
        if not self.active:
            return .6
        ids = torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        ids = ids[self.age[ids]>0]
        idx = self.profile[ids]*len(PHASES)+self.phase[ids]
        self.phase_ends += torch.bincount(idx,minlength=len(self.counts))
        failed = self._env.termination_manager.terminated[ids]
        self.phase_fails += torch.bincount(idx[failed],minlength=len(self.counts))
        step = self._env.common_step_counter
        if (self.last_check_step == self.start_step and step-self.start_step >= 120) or step//2400 > self.last_check_step//2400:
            self._report(step)
        return .6

    def _report(self,step):
        counts = self.counts.tolist()
        means = (self.values / self.counts.clamp_min(1)[:,None]).tolist()
        peaks, ends, fails = self.phase_pitch_max.tolist(), self.phase_ends.tolist(), self.phase_fails.tolist()
        details = {}
        for i,n in enumerate(counts):
            if not (n or ends[i]):
                continue
            row = dict(samples=int(n),ended=int(ends[i]),failures=int(fails[i]))
            if n:
                row.update(zip(FIELDS,means[i]))
                row['max_abs_pitch_deg']=math.degrees(peaks[i])
                for foot in range(2):
                    side=('right','left')[foot]
                    count=means[i][len(FIELDS)+2+foot]
                    row[side+'_completed_stance_count']=round(count*n)
                    row[side+'_mean_stance_impulse_Ns']=means[i][len(FIELDS)+foot]/count if count else None
            details[PROFILES[i//len(PHASES)]+'/'+PHASES[i%len(PHASES)]]=row
        n,travel,after=self.stop_events.tolist()
        report=dict(iteration=step//24,profiles_started=dict(zip(PROFILES,self.profile_counts.tolist())),
                    stages=details,completed_forward_stops=int(n),
                    mean_forward_braking_distance_m=travel/n if n else None,
                    mean_forward_displacement_next_1s_m=after/n if n else None)
        report.update(self.clearance_report())
        if self.output:
            with (self.output/f"{self.metrics_prefix}_metrics.jsonl").open('a') as f:
                f.write(json.dumps(report,allow_nan=False)+'\n')
            (self.output/f"{self.metrics_prefix}_status.json").write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        self.last_check_step=step
        for buffer in (self.counts,self.values,self.phase_pitch_max,self.phase_ends,self.phase_fails,self.stop_events,self.profile_counts):
            buffer.zero_()


def configure(cfg, contract):
    cfg.commands.base_velocity.class_type = TransitionCommand
    cfg.scene.robot.class_type = transition_rewards.FootVelocityArticulation
    cfg.scene.transition_foot_forces = cfg.scene.contact_forces.replace(
        prim_path=cfg.scene.contact_forces.prim_path.rsplit('/',1)[0]+'/Link_[RL]6',
        history_length=cfg.decimation,track_air_time=False)
    assert cfg.decimation==4 and abs(cfg.scene.contact_forces.update_period-.005)<1e-8
    sensor = SceneEntityCfg('transition_foot_forces',body_names=['Link_R6','Link_L6'],preserve_order=True)
    feet = SceneEntityCfg('robot',body_names=['Link_R6','Link_L6'],preserve_order=True)
    cfg.rewards.gait = RewardTermCfg(func=transition_rewards.gait,weight=1.,params={'sensor_cfg':sensor})
    cfg.rewards.contact_schedule = RewardTermCfg(func=transition_rewards.contact_schedule,weight=.5,params={'sensor_cfg':sensor})
    cfg.rewards.foot_heading = RewardTermCfg(func=transition_rewards.foot_heading,weight=-.3,params={'asset_cfg':feet})
    cfg.rewards.flat_orientation = RewardTermCfg(func=transition_rewards.orientation,weight=-.3)
    cfg.rewards.base_angular.weight = -.05
    for key in ('mode_probabilities','forward_bins_equal_probability','metrics_bins','pitch_free_band_degrees',
                'forward_speed_bins','forward_mode_range'):
        contract.pop(key,None)
    contract.update(variant='running_forward_transitions_scratch',profile_probabilities=dict(zip(PROFILES,PROBABILITIES)),
        partial_speed_mps=[.1,.3],phase_metrics=list(PHASES),zero_before_launch_s=[1.5,3.],
        peak_hold_s=[2.5,5.],recovery_s=[2.,3.],forward_full_target_mps=.6,
        landing_samples_per_step=4,contact_axis='world vertical for contact schedule; vector norm for swing cost',
        stance_impulse='measured per foot on completed >5 N vertical contact intervals; Ns',
        straight_toe_tolerances_deg={'relative':6.,'mean':4.},steady_pitch='continuous; signed atan(command_ax/g) during ramps',
        root_acceleration='phase diagnostics only; no six-axis acceleration penalty in this comparison')


def verify(env):
    term = env.command_manager.get_term('base_velocity')
    assert isinstance(term,TransitionCommand) and not term.active
    ids = torch.arange(env.num_envs,device=env.device)
    counts = torch.zeros(len(PROFILES),device=env.device)
    for _ in range(max(4,math.ceil(8192/env.num_envs))):
        term.reset(ids)
        counts += torch.bincount(term.profile,minlength=len(PROFILES))
    torch.testing.assert_close(counts/counts.sum(),term.target.new_tensor(PROBABILITIES),rtol=0,atol=.022)
    # Exercise all three forward sequences and a backward stop through their ordinary command path.
    term.profile[ids[:4]]=term.mode.new_tensor([0,1,2,4])
    term.scripted[ids[:4]]=True
    term.peak[ids[:4]]=term.target.new_tensor([.6,.6,.3,-.3])
    term.partial[ids[1]]=.3
    term.timings[ids[:4]]=term.target.new_tensor([[2,6,6,14,1.2],[2,6,10,16,.6],
                                                  [2,6,6,14,.6],[2,6,6,14,.6]])
    seen=torch.zeros(4,len(PHASES),dtype=torch.bool,device=env.device)
    targets=[]
    biggest=term.target.new_zeros(3)
    for t in range(670):
        term.age.fill_(t)
        old=term.command.clone()
        term._update_command()
        biggest=torch.maximum(biggest,(term.command-old).abs().amax(0))
        seen[ids[:4],term.phase[:4]]=True
        if t in (50,220,470,635):
            targets.append(term.command[:4,0].clone())
    torch.testing.assert_close(torch.stack(targets),term.target.new_tensor([[0,0,0,0],[.6,.6,.3,-.3],[0,.3,0,0],[0,0,0,0]]))
    assert torch.all(biggest<=term.increment+1e-6) and seen[1,:7].all()
    robot=env.scene['robot']
    assert robot.foot_velocity_history.shape==(env.num_envs,4,2,2)
    contact_cfg=env.reward_manager.get_term_cfg('gait').params['sensor_cfg']
    forces,speed=transition_rewards.foot_samples(env,contact_cfg)
    assert forces.shape==(env.num_envs,4,2,3) and speed.shape==(env.num_envs,4,2)
    x=term.target.new_tensor([[0.,0.],[-.14,.14],[.14,.14]])
    cmd=term.target.new_tensor([[.3,0,0]]).expand(3,-1)
    straight=transition_rewards.toe_cost(x,cmd)
    assert straight[0]==0 and straight[1]>0 and straight[2]>0
    assert transition_rewards.toe_cost(x,-cmd)[1]==straight[1]
    assert transition_rewards.toe_cost(x,term.target.new_tensor([[0,.3,0]]).expand_as(cmd))[1]==0
    assert cfg_order(env)==['Link_R6','Link_L6']
    env.reset()
    return dict(passed=True,profile_draws=int(counts.sum()),profile_fractions=dict(zip(PROFILES,(counts/counts.sum()).tolist())),
                transition_phases_exercised=True,command_slew_step_max=biggest.tolist(),substeps=4,
                right_left_order=True,toe_counterexamples_pass=True)


def cfg_order(env):
    cfg=env.reward_manager.get_term_cfg('gait').params['sensor_cfg']
    sensor=env.scene.sensors[cfg.name]
    ids=cfg.body_ids
    return sensor.body_names[ids] if isinstance(ids,slice) else [sensor.body_names[i] for i in ids]
