"""HumoSlope V2: retain the validated flat gait, specialize priors on slopes.

Training-only terrain truth. No actor dimensions, motor settings or deployment
interfaces change. Added through run.py --revision v2; V1 remains reproducible.
"""
import torch
from isaaclab.managers import RewardTermCfg as RewTerm, ManagerTermBase
from isaaclab.utils import configclass
from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope.terrain import CompoundTrackCfg, compound_track
import copy
import numpy as np
from isaaclab.utils.math import quat_apply_inverse
from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope import mdp, math_utils as hm
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2 import body_env_cfg as baseline
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp import rewards as original
from revision_v2_math import flat_weight, clearance_loss, CycleProgress, REVISION_DETAIL, pitch_excess


def terrain_state(env):
    s=mdp.state(env)
    if hasattr(s, 'v2_flat'): return s
    # Wide critic lookahead must not relax upright constraints while feet/root
    # are still on the flat approach. Fit the central 0.6 x 0.6 m support area.
    mask=(s.points[..., :2].abs()<=.301).all(-1)
    plane=hm.fit_plane(s.points, mask)
    s.v2_flat=flat_weight(plane.normal, plane.valid)
    s.v2_plane=plane
    s.v2_slope=(1-s.v2_flat)*plane.valid
    env.extras['log']['HumoSlopeV2/flat_weight']=s.v2_flat.mean()
    return s


def upright(env):
    s=terrain_state(env)
    flat=s.v2_flat>.95
    tilt=torch.acos((-s.robot.data.projected_gravity_b[:,2]).clamp(-1,1))*180/torch.pi
    env.extras['log']['HumoSlopeV2/flat_tilt_mean_deg']=(tilt*flat).sum()/flat.sum().clamp_min(1)
    return (1.+s.v2_flat)*s.robot.data.projected_gravity_b[:, :2].square().sum(-1)


def terrain_angular_velocity(env):
    s=terrain_state(env)
    omega=s.robot.data.root_ang_vel_b
    # Preserve roll stabilization; allow somewhat more pitch motion on ramps.
    return omega[:,0].square() + (.6+.4*s.v2_flat)*omega[:,1].square()


def terrain_joint_deviation(env, asset_cfg, slope_scale):
    s=terrain_state(env)
    scale=slope_scale+(1.-slope_scale)*s.v2_flat
    return scale*original.joint_deviation_l1(env,asset_cfg)


def flat_pitch_excess(env):
    s=terrain_state(env)
    return s.v2_flat*pitch_excess(s.robot.data.projected_gravity_b)


def feet_slide(env, sensor_cfg, asset_cfg):
    # Existing contact/foot-speed definition; double only on flat ground.
    s=terrain_state(env)
    return (1.+s.v2_flat)*original.feet_slide(env,sensor_cfg,asset_cfg)


def base_height(env):
    s=terrain_state(env)
    # Local plane directly below root, not average height of the lookahead scan.
    n=s.v2_plane.normal;c=s.v2_plane.center
    floor=c[:,2]+(n[:,:2]*c[:,:2]).sum(-1)/n[:,2].clamp_min(.2)
    error=(-floor-baseline.W1196_NOMINAL_BASE_HEIGHT).square()
    return torch.where(s.v2_plane.valid, s.v2_flat*error, torch.zeros_like(error))


def feet_flat(env, asset_cfg):
    s=terrain_state(env)
    return s.v2_flat*original.feet_flat(env, asset_cfg) + s.v2_slope*mdp.slope_feet_alignment(env)


def normal_velocity(env):
    s=terrain_state(env)
    return s.v2_flat*s.robot.data.root_lin_vel_b[:,2].square()+s.v2_slope*mdp.normal_velocity_l2(env)


def track_velocity(env):
    s=mdp.state(env)
    # Heading frame removes a reward incentive to pitch the torso to transform
    # vertical/forward velocity into the requested body-x component.
    velocity=quat_apply_inverse(s.heading, s.robot.data.root_lin_vel_w)
    return torch.exp(-4*(s.command[:,:2]-velocity[:,:2]).square().sum(-1))


def track_yaw(env):
    s=mdp.state(env)
    return torch.exp(-4*(s.command[:,2]-s.robot.data.root_ang_vel_w[:,2]).square())


def flat_clearance(env):
    s=terrain_state(env)
    # Use the same foot-body-to-sole convention as baseline clearance, rather
    # than mixing its 6 cm target with the HumoSlope sole-center coordinates.
    feet_ids=env._hs_ids[0]
    feet=s.robot.data.body_pos_w[:,feet_ids]
    hits=env.scene['height_scanner'].data.ray_hits_w
    good=torch.isfinite(hits).all(-1)
    dist=torch.linalg.vector_norm(feet[:,:,None,:2]-torch.nan_to_num(hits[:,None,:,:2]),dim=-1)
    dist=dist.masked_fill(~good[:,None],float('inf'))
    floor=hits[:,:,2].gather(1,dist.argmin(-1))
    height=feet[:,:,2]-baseline.W1196_FOOT_HEIGHT_OFFSET-torch.nan_to_num(floor)
    phase=original._get_leg_phases(env)
    active=(s.command[:,:2].norm(dim=-1)>.08)&good.any(-1)
    return clearance_loss(height,phase,env.cfg.gait.stance_ratio)*s.v2_flat*active


class CycleProgressReward(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.buffer = CycleProgress(env.num_envs, round(.6/env.step_dt), env.device)
        self.last_step = None
        self.exposure = torch.zeros(4, device=env.device)
        env._hs_v2_cycle_owner = self

    def reset(self, env_ids=None):
        self.buffer.reset(env_ids)

    def update(self, env):
        if self.last_step == env.common_step_counter:
            return
        self.last_step = env.common_step_counter
        s = terrain_state(env)
        velocity = quat_apply_inverse(s.heading, s.robot.data.root_lin_vel_w)
        self.buffer.update(s.command, velocity)
        moving = (s.command[:, :2].norm(dim=-1) > .08) & s.v2_plane.valid
        grade = torch.atan2(s.v2_plane.normal[:, :2].norm(dim=-1), s.v2_plane.normal[:, 2])
        on_slope = moving & (grade >= 3*torch.pi/180)
        along_grade, _ = hm.motion_grade(s.v2_plane.normal, s.command)
        self.exposure += torch.stack((moving.sum(), on_slope.sum(),
            (on_slope & (along_grade > .01)).sum(),
            (on_slope & (along_grade < -.01)).sum())) * env.step_dt
        for name, value in zip(('moving_env_seconds','slope_env_seconds','uphill_env_seconds','downhill_env_seconds'), self.exposure):
            env.extras['log']['HumoSlopeV2/'+name] = value.clone()
        env.extras['log']['HumoSlopeV2/slope_exposure_ratio'] = self.exposure[1]/self.exposure[0].clamp_min(1)
        env.extras['log']['HumoSlopeV2/cycle_valid_fraction'] = (self.buffer.count == self.buffer.window).float().mean()

    def __call__(self, env):
        self.update(env)
        return self.buffer.score


def moving_prior_gate(env):
    owner = env._hs_v2_cycle_owner
    owner.update(env)
    moving = mdp.state(env).command[:, :2].norm(dim=-1) > .08
    return torch.where(moving, owner.buffer.progress, 1.)


def slope_zmp(env): return terrain_state(env).v2_slope*moving_prior_gate(env)*mdp.zmp_reward(env)
def slope_com(env): return terrain_state(env).v2_slope*moving_prior_gate(env)*mdp.com_reward(env)
def slope_bio(env): return terrain_state(env).v2_slope*moving_prior_gate(env)*mdp.biomechanics_reward(env)
def slope_swing(env): return terrain_state(env).v2_slope*moving_prior_gate(env)*mdp.swing_reward(env)


def fixed_grade_track(difficulty, cfg):
    terrain = copy.copy(cfg)
    terrain.max_grade_deg = np.random.uniform(cfg.min_grade_deg, cfg.max_grade_deg)
    return compound_track(.999, terrain)


@configclass
class FixedGradeTrackCfg(CompoundTrackCfg):
    function = fixed_grade_track
    min_grade_deg: float = 3.
    max_grade_deg: float = 8.


def apply_terrain(cfg):
    cfg.scene.terrain.terrain_generator.num_cols = 20
    terrains = cfg.scene.terrain.terrain_generator.sub_terrains
    terrains['ridge'].proportion = .15 if cfg.humoslope_stage == 1 else .1
    terrains['trough'].proportion = .15 if cfg.humoslope_stage == 1 else .1
    terrains['fixed_ridge'] = FixedGradeTrackCfg(proportion=.15)
    terrains['fixed_trough'] = FixedGradeTrackCfg(proportion=.15, profile_sign=-1.)
    assert abs(sum(t.proportion for t in terrains.values())-1.) < 1.e-6


def apply(cfg):
    original_cfg=baseline.BodyRewardsCfg()
    cfg.humoslope_revision='v2'
    cfg.humoslope_revision_detail=REVISION_DETAIL
    apply_terrain(cfg)
    cfg.rewards.flat_orientation=RewTerm(func=upright,weight=-1.)
    cfg.rewards.base_angular=RewTerm(func=terrain_angular_velocity,weight=-.05)
    cfg.rewards.joint_deviation_legs=RewTerm(func=terrain_joint_deviation,weight=-.5,
        params={**original_cfg.joint_deviation_legs.params,'slope_scale':.5})
    cfg.rewards.joint_deviation_hip_yaw=RewTerm(func=terrain_joint_deviation,weight=-.1,
        params={**original_cfg.joint_deviation_hip_yaw.params,'slope_scale':.5})
    cfg.rewards.flat_pitch_excess=RewTerm(func=flat_pitch_excess,weight=-.2)
    cfg.rewards.feet_slide=RewTerm(func=feet_slide,weight=-.2,params=original_cfg.feet_slide.params)
    cfg.rewards.base_height=RewTerm(func=base_height,weight=-2.)
    cfg.rewards.feet_flat=RewTerm(func=feet_flat,weight=-.3,
        params={'asset_cfg':original_cfg.feet_flat.params['asset_cfg']})
    cfg.rewards.base_linear_velocity=RewTerm(func=normal_velocity,weight=original_cfg.base_linear_velocity.weight)
    cfg.rewards.track_lin_vel_xy=RewTerm(func=track_velocity,weight=1.)
    cfg.rewards.track_ang_vel_z=RewTerm(func=track_yaw,weight=1.)
    cfg.rewards.cycle_progress=RewTerm(func=CycleProgressReward,weight=.5)
    cfg.rewards.flat_swing_shortfall=RewTerm(func=flat_clearance,weight=-.2)
    if cfg.humoslope_stage==1:
        cfg.rewards.slope_zmp=RewTerm(func=slope_zmp,weight=.1)
    else:
        cfg.rewards.bsga_com=RewTerm(func=slope_com,weight=.15)
        cfg.rewards.bsga_bio=RewTerm(func=slope_bio,weight=.05)
        cfg.rewards.bsga_swing=RewTerm(func=slope_swing,weight=.05)
    # Explicitly keep PACE, command limits, randomization, gait timing, symmetry,
    # and actor observations inherited from V1.
