"""Forward-pitch recovery in V13. All applied wrenches are simulation-only."""
import math
import torch
from isaaclab.managers import RewardTermCfg
from isaaclab.utils.math import quat_apply
from w1196_v12.configuration import RunningCommand
from unitree_rl_lab.tasks.locomotion.robots.w1196_v10.rewards import velocity_yaw_frame

HIGH_SPEED = .45
PULSE_STEPS = 6
TORQUE_NM = (12., 16.)
PULSE_PROBABILITY = .25
WINDOW_STEPS = 25
ENTRY_PITCH = math.radians(6.)
SETTLED_PITCH = math.radians(8.)


class RecoveryWindow:
    """One cost window per forward lean, ending within two alternating steps."""
    def __init__(self, n, device):
        self.age = torch.zeros(n, device=device, dtype=torch.long)
        self.armed = torch.ones_like(self.age, dtype=torch.bool)
        self.air = torch.zeros(n, 2, device=device, dtype=torch.long)
        self.wait = torch.zeros_like(self.age)
        self.touches = torch.zeros_like(self.age)
        self.last_foot = torch.full_like(self.age, -1)
        self.placement = torch.zeros(n, device=device)
        self.stats = torch.zeros(10, device=device, dtype=torch.float64)

    def reset(self, ids):
        self.stats[3] += (self.age[ids] > 0).sum()
        self.age[ids] = self.air[ids] = self.wait[ids] = self.touches[ids] = 0
        self.last_foot[ids] = -1
        self.armed[ids] = True
        self.placement[ids] = 0.

    def step(self, eligible, pitch, pitch_rate, vx, cmd, vertical, foot_x, weight):
        # Accept 15 of the last 20 ms above a quarter of body weight. A foot
        # already supporting the robot when a lean starts cannot be the catch.
        loaded = (vertical > (.25 * weight)[:, None, None]).float().mean(1) >= .75
        airborne = (vertical < 5.).all(1)
        touchdown = loaded & (self.air >= 2)
        self.air = torch.where(airborne, (self.air+1).clamp_max(2),
                               torch.where(loaded, 0, self.air))
        active = self.age > 0
        self.armed |= ~active & ((pitch < math.radians(4.)) | ~eligible)
        start = ~active & self.armed & eligible & (pitch > ENTRY_PITCH) & (pitch_rate > .20)
        self.armed &= ~start
        self.touches = torch.where(start, 0, self.touches)
        self.last_foot = torch.where(start, -1, self.last_foot)
        self.wait = torch.where(start, 0, self.wait)
        single_arrival = touchdown.sum(1) == 1
        touchdown &= active[:, None] & eligible[:, None]
        touchdown[:, 0] &= self.last_foot != 0
        touchdown[:, 1] &= self.last_foot != 1
        # A recovering foot may take load before the old support foot lifts.
        # Two simultaneous new contacts do not identify an alternating catch.
        landing = touchdown.any(1) & single_arrival
        side = touchdown[:, 1].long()
        selected_x = foot_x.gather(1, side[:, None]).squeeze(1)
        self.placement = torch.where(landing, selected_x, self.placement)
        self.last_foot = torch.where(landing, side, self.last_foot)
        self.touches += landing.long()
        still_loaded = loaded.gather(1, self.last_foot.clamp_min(0)[:, None]).squeeze(1)
        waiting = (self.wait > 0) & still_loaded & active & eligible
        assess = waiting & (self.wait == 1) & ~landing
        self.wait = torch.where(landing, 2, torch.where(waiting, self.wait-1, 0))
        # Costs only: inducing a lean cannot earn a recovery bonus.
        rate_cost = (pitch_rate.clamp_min(0.) / 1.5).clamp_max(1.)
        angle_cost = ((pitch-ENTRY_PITCH).clamp_min(0.) / math.radians(12.)).clamp_max(1.)
        speed_cost = ((cmd-vx).clamp_min(0.) / cmd.clamp_min(HIGH_SPEED)).clamp_max(1.)
        foot_cost = ((.02-self.placement)/.06).clamp(0.,1.)
        effort = ((active | start) & eligible) * (.15 + .4*angle_cost + .3*rate_cost + .15*speed_cost)
        effort += assess * (foot_cost + rate_cost + speed_cost)
        success = assess & (self.placement >= 0.) & (pitch <= SETTLED_PITCH) & (pitch_rate <= .15) & (vx >= .8*cmd)
        expired = active & ~success & ((self.age >= WINDOW_STEPS) | (assess & (self.touches >= 2)) | ~eligible)
        effort += 2. * (expired & eligible)
        self.age = torch.where((active | start) & ~(success | expired), self.age+1, 0)
        self.stats += torch.stack((start.sum(), success.sum(), expired.sum(), torch.zeros_like(start.sum()),
            (assess & (self.last_foot==0)).sum(), (assess & (self.last_foot==1)).sum(),
            (success & (self.last_foot==0)).sum(), (success & (self.last_foot==1)).sum(),
            (assess*(cmd-vx)).sum(), assess.sum()))
        return effort


class RecoveryCommand(RunningCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert abs(env.step_dt-.02) < 1.e-8
        self.recovery_window = RecoveryWindow(self.num_envs, self.device)
        self.pulse_at = torch.full_like(self.age, -1)
        self.pulse_left = torch.zeros_like(self.age)
        self.pulse_nm = torch.zeros_like(self.peak)
        self.base_torque = self.target.new_zeros(self.num_envs,1,3)
        ids, _ = env.scene['robot'].find_bodies('base')
        assert len(ids) == 1
        self.base_ids = torch.tensor(ids,device=self.device,dtype=torch.int32)
        self.pulse_phase_counts = self.target.new_zeros(4)
        self.sole_centers = self.endpoints.mean(1)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        result = super().reset(env_ids)
        self.recovery_window.reset(ids)
        self.pulse_left[ids] = 0
        self.base_torque[ids] = 0.
        u = torch.rand(self.peak[ids].shape+(3,), device=self.device)
        # Only the two 0.60 m/s forward profiles, once per selected episode.
        # Spread the pulse over a full second of cruise, independent of gait phase.
        selected = (self.profile[ids] < 2) & (u[:,0] < PULSE_PROBABILITY)
        time_s = self.timings[ids,0] + 1.2 + .5 + u[:,1]
        self.pulse_at[ids] = torch.where(selected, (time_s/self._env.step_dt).round().long(), -1)
        self.pulse_nm[ids] = TORQUE_NM[0] + (TORQUE_NM[1]-TORQUE_NM[0])*u[:,2]
        return result

    def cruise(self):
        cmd = self.command
        return ((cmd[:,0] >= HIGH_SPEED) & (cmd[:,1].abs()<.08) & (cmd[:,2].abs()<.15)
                & (self.longitudinal_accel.abs()<.001))

    def _update_command(self):
        super()._update_command()
        if not self.active:
            return
        robot = self._env.scene['robot']
        eligible = self.cruise()
        start = ((self.age == self.pulse_at) & eligible & (velocity_yaw_frame(self._env)[:,0] >= .35)
                 & (robot.data.projected_gravity_b[:,0].abs() < math.sin(ENTRY_PITCH)))
        self.pulse_left = torch.where(start, PULSE_STEPS, self.pulse_left)
        self.base_torque[:,0,1] = torch.where((self.pulse_left>0) & eligible, self.pulse_nm, 0.)
        robot.permanent_wrench_composer.set_forces_and_torques(torques=self.base_torque,body_ids=self.base_ids)
        self.pulse_left = torch.where(eligible, (self.pulse_left-1).clamp_min(0), 0)
        bins = (4*self.gait_phase()).long().clamp(0,3)
        self.pulse_phase_counts.scatter_add_(0,bins,start.to(self.target.dtype))

    def clearance_report(self):
        report = super().clearance_report()
        n, success, expired, reset, right, left, good_r, good_l, loss, measured = self.recovery_window.stats.tolist()
        closed = success + expired + reset
        report['forward_recovery_cumulative'] = dict(triggered=int(n),closed=int(closed),
            within_two_steps=int(success),failed_or_command_ended=int(expired),reset_while_open=int(reset),
            success_fraction=success/closed if closed else None,
            assessed_landings_RL=[int(right),int(left)], successful_landings_RL=[int(good_r),int(good_l)],
            mean_command_minus_speed_at_assessment_mps=loss/measured if measured else None,
            applied_pulses_by_phase_quarter=self.pulse_phase_counts.tolist())
        return report


def sole_forward_positions(term, data):
    centers = data.body_link_pos_w[:,term.foot_ids] + quat_apply(
        data.body_link_quat_w[:,term.foot_ids], term.sole_centers.expand(data.root_link_pos_w.shape[0],-1,-1))
    relative = centers[:,:,:2] - data.root_link_pos_w[:,None,:2]
    heading = torch.stack((data.heading_w.cos(),data.heading_w.sin()),1)
    return (relative * heading[:,None]).sum(2)


def recovery_cost(env,sensor_cfg):
    term = env.command_manager.get_term('base_velocity')
    if not term.active:
        return torch.zeros_like(term.peak)
    data = env.scene['robot'].data
    foot_x = sole_forward_positions(term, data)
    vertical = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:,:,sensor_cfg.body_ids,2]
    pitch = data.projected_gravity_b[:,0].clamp(-1.,1.).asin()
    # Euler pitch derivative from body-frame angular velocity (flat or rolled body).
    g = data.projected_gravity_b
    rate = (-g[:,2]*data.root_ang_vel_b[:,1] + g[:,1]*data.root_ang_vel_b[:,2]) / (1.-g[:,0].square()).clamp_min(.01).sqrt()
    return term.recovery_window.step(term.cruise(),pitch,rate,velocity_yaw_frame(env)[:,0],term.command[:,0],
                                     vertical,foot_x,term.weight_N)


def configure(cfg,contract):
    cfg.commands.base_velocity.class_type = RecoveryCommand
    cfg.rewards.forward_recovery = RewardTermCfg(func=recovery_cost,weight=-1.,
        params={'sensor_cfg':cfg.rewards.support_transfer.params['sensor_cfg']})
    contract.update(variant='flat_running_fixed050_forward_recovery',
        forward_recovery=dict(high_speed_mps=HIGH_SPEED,trigger_pitch_deg=6.,trigger_pitch_rate_rad_s=.20,
        recovery_pitch_deg=8.,recovery_pitch_rate_max_rad_s=.15,min_speed_fraction=.8,
        recovery_window_s=.5,minimum_loaded_fraction=.25,load_assessment_after_touchdown_s=.04,
        pulse_probability_per_full_forward_episode=PULSE_PROBABILITY,pulse_duration_s=.12,
        pulse_torque_Nm=list(TORQUE_NM),axis='base local +Y',weight=-1.))


def verify_recovery(env):
    """Exercise real weight/sole bindings, reset isolation and the two-step state machine."""
    term = env.command_manager.get_term('base_velocity')
    assert isinstance(term, RecoveryCommand) and not term.active
    assert env.cfg.gait.fast_forward_period == env.cfg.gait.period == .5
    assert torch.isfinite(term.weight_N).all() and (term.weight_N > 0).all()
    assert term._env.reward_manager.get_term_cfg('forward_recovery').weight == -1.
    robot = env.scene['robot']
    ids = torch.tensor([0,1],device=term.device)
    test = term.base_torque[:2].clone()
    test[:,0,1] = TORQUE_NM[0]
    composer = robot.permanent_wrench_composer
    composer.set_forces_and_torques(torques=test,body_ids=term.base_ids,env_ids=ids)
    try:
        torch.testing.assert_close(composer.composed_torque_as_torch[:2,term.base_ids.long()],test)
        composer.reset(ids[:1])
        assert not composer.composed_torque_as_torch[0].any()
        torch.testing.assert_close(composer.composed_torque_as_torch[1,term.base_ids.long()],test[1])
    finally:
        composer.reset(ids)
    n=6
    z=torch.zeros(n,device=term.device)
    weights=z+100.
    eligible=torch.ones_like(z,dtype=torch.bool)
    eligible[4]=False
    foot=z.new_full((n,2),.04)
    foot[2,0]=-.06
    contact=z.new_zeros(n,4,2)
    state=RecoveryWindow(n,term.device)
    def step(pitch,rate,vx):
        return state.step(eligible,pitch,rate,vx,z+.6,contact,foot,weights)
    contact[0,:,1] = 50.  # Old support remains on the ground through the right catch.
    assert not step(z,z,z+.6).any()
    step(z,z,z+.6)
    step(z+.14,z+.4,z+.6)
    assert state.age.tolist()==[1,1,1,1,0,1]
    # Right, left, misplaced right, right then slowdown, ineligible, never lands.
    contact[0,:,0]=contact[1,:,1]=contact[2,:,0]=contact[3,:,0]=contact[4,:,1]=50.
    vx=z+.6;vx[3]=.1
    step(z+.1,z,vx);step(z+.1,z,vx)
    cost=step(z+.1,z,vx)
    assert state.age.tolist()[:2]==[0,0] and state.age[2]>0 and state.age[3]>0
    assert cost[2]>cost[0] and cost[3]>cost[0] and cost[4]==0
    for _ in range(WINDOW_STEPS):
        step(z+.1,z,vx)
    assert not state.age.any() and int(state.stats[0])==5 and int(state.stats[1])==2
    assert int(state.stats[2])==3 and state.stats[6:8].tolist()==[1.,1.]
    return dict(fixed_clock_s=.5,torque_axis='local base +Y', torque_Nm=list(TORQUE_NM),
        wrench_write_and_partial_reset_checked=True,actual_contact_channels_right_left=term.foot_ids,
        two_sided_loaded_landing_checked=True,overlapping_stance_checked=True, missed_landing_timeout_checked=True,
        speed_loss_and_rearward_landing_cost_checked=True,side_command_without_cost_checked=True)
