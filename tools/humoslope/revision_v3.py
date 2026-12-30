"""V3: baseline rewards, directed flat-to-ramp exposure, unchanged PACE/actor."""
import copy
import math
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.managers import RewardTermCfg as RewTerm, CurriculumTermCfg as CurrTerm, ManagerTermBase
from isaaclab.utils.math import quat_from_euler_xyz, quat_apply, quat_apply_inverse
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2 import body_env_cfg as baseline
from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope import mdp, math_utils as hm
from revision_v2 import terrain_state, track_velocity, track_yaw

REVISION_DETAIL='20261113_baseline_directed_contact_teacher'


def slope_envs(env):
    # Stage-I terrain columns: flat .4, ridge .3, trough .3, assigned by midpoint.
    cols=env.cfg.scene.terrain.terrain_generator.num_cols
    return (env.scene.terrain.terrain_types+.5)/cols >= .4


def reset_base(env, env_ids, pose_range, velocity_range):
    baseline.mdp.reset_root_state_uniform(env,env_ids,pose_range,velocity_range)
    ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    if not hasattr(env,'v3_directed'):
        env.v3_directed=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    env.v3_directed[ids]=slope_envs(env)[ids] & (torch.rand(len(ids),device=env.device)<.5)
    selected=ids[env.v3_directed[ids]]
    if len(selected):
        r=env.scene['robot'];n=len(selected)
        sign=torch.where(torch.rand(n,device=env.device)<.5,-1.,1.)
        pose=r.data.default_root_state[selected,:7].clone()
        pose[:,:3]+=env.scene.env_origins[selected]
        # Entire robot starts on the central flat, 0.35..0.45 m before the ramp.
        pose[:,0]+=sign*torch.empty(n,device=env.device).uniform_(.8,.9)
        pose[:,1]+=torch.empty(n,device=env.device).uniform_(-.1,.1)
        yaw=torch.where(sign>0,0.,math.pi)+torch.empty(n,device=env.device).uniform_(-.05,.05)
        pose[:,3:7]=quat_from_euler_xyz(torch.zeros_like(yaw),torch.zeros_like(yaw),yaw)
        r.write_root_pose_to_sim(pose,selected)
        r.write_root_velocity_to_sim(torch.zeros(n,6,device=env.device),selected)


class StratifiedCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        b=torch.rand(len(ids),device=self.device)
        # General commands: zero10%, forward30%, backward15%, lateral20%, turn15%, mixed10%.
        zero=b<.1;forward=(b>=.1)&(b<.4);back=(b>=.4)&(b<.55)
        side=(b>=.55)&(b<.75);turn=(b>=.75)&(b<.9)
        pure=b<.9;self.vel_command_b[ids[pure]]=0.
        self.vel_command_b[ids[forward],0]=torch.empty(int(forward.sum()),device=self.device).uniform_(.15,.5)
        self.vel_command_b[ids[back],0]=torch.empty(int(back.sum()),device=self.device).uniform_(-.3,-.1)
        for mask,axis,lo,hi in [(side,1,.1,.3),(turn,2,.3,1.)]:
            count=int(mask.sum());sign=torch.where(torch.rand(count,device=self.device)<.5,-1.,1.)
            self.vel_command_b[ids[mask],axis]=sign*torch.empty(count,device=self.device).uniform_(lo,hi)
        self.is_standing_env[ids]=zero
        if hasattr(self._env,'v3_directed'):
            d=ids[self._env.v3_directed[ids]]
            if len(d):
                level=self._env.scene.terrain.terrain_levels[d]
                speed=torch.empty(len(d),device=self.device).uniform_(.2,.35)
                # High speed is introduced only after complete successful traversals.
                fast=(level>=3)&(torch.rand(len(d),device=self.device)<.5)
                speed[fast]=torch.empty(int(fast.sum()),device=self.device).uniform_(.35,.5)
                self.vel_command_b[d]=0.;self.vel_command_b[d,0]=speed
                self.is_standing_env[d]=False;self.time_left[d]=1000.


def height_band(env,target_height,sensor_cfg):
    s=terrain_state(env);n=s.v2_plane.normal;c=s.v2_plane.center
    floor=c[:,2]+(n[:,:2]*c[:,:2]).sum(-1)/n[:,2].clamp_min(.2)
    error=-floor-baseline.W1196_NOMINAL_BASE_HEIGHT
    # Preserve the baseline flat height term; permit 8 cm variation on ramps.
    flat=baseline.mdp.base_height_l2(env,target_height=target_height,sensor_cfg=sensor_cfg)
    slope=(error.abs()-.08).clamp_min(0).square()
    return s.v2_flat*flat+(1-s.v2_flat)*slope*s.v2_plane.valid


def normal_velocity(env):
    s=terrain_state(env)
    normal=quat_apply(s.heading,s.v2_plane.normal)
    return s.v2_flat*s.robot.data.root_lin_vel_b[:,2].square()+(1-s.v2_flat)*(s.robot.data.root_lin_vel_w*normal).sum(-1).square()


def feet_alignment(env,asset_cfg):
    s=terrain_state(env)
    hits=env.scene['height_scanner'].data.ray_hits_w
    feet_ids=env._hs_ids[0]
    feet=s.robot.data.body_pos_w[:,feet_ids]
    good=torch.isfinite(hits).all(-1)
    distance=(feet[:,:,None,:2]-torch.nan_to_num(hits[:,None,:,:2])).square().sum(-1)
    distance=distance.masked_fill(~good[:,None],float('inf'))
    nearest=distance.topk(12,largest=False).indices
    points=hits[:,None].expand(-1,2,-1,3).gather(2,nearest[...,None].expand(-1,-1,-1,3))
    planes=hm.fit_plane(points.reshape(-1,12,3))
    normal=planes.normal.reshape(-1,2,3)
    local=quat_apply_inverse(s.robot.data.body_quat_w[:,feet_ids],normal)
    error=(local[:,:,1].square()+.1*local[:,:,0].square())
    slope=(error*(s.magnitude>5)*planes.valid.reshape(-1,2)).sum(-1)
    flat=baseline.mdp.feet_flat(env,asset_cfg)
    return s.v2_flat*flat+(1-s.v2_flat)*slope


class Diagnostics(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.exposure=torch.zeros(2,device=env.device)
    def __call__(self,env):
        s=terrain_state(env);moving=s.command[:,:2].norm(dim=-1)>.08
        on_slope=torch.atan2(s.v2_plane.normal[:,:2].norm(dim=-1),s.v2_plane.normal[:,2])>=math.radians(3)
        self.exposure+=torch.stack((moving.sum(),(moving&on_slope&s.v2_plane.valid).sum()))*env.step_dt
        log=env.extras['log']
        log['HumoSlopeV3/slope_exposure_ratio']=self.exposure[1]/self.exposure[0].clamp_min(1)
        log['HumoSlopeV3/directed_fraction']=env.v3_directed.float().mean() if hasattr(env,'v3_directed') else 0.
        log['HumoSlopeV3/slope_terrain_level']=env.scene.terrain.terrain_levels[slope_envs(env)].float().mean()
        straight=s.command[:,2].abs()<.1
        log['HumoSlopeV3/straight_yaw_rms']=torch.sqrt((s.robot.data.root_ang_vel_w[:,2].square()*straight).sum()/straight.sum().clamp_min(1))
        return torch.zeros(env.num_envs,device=env.device)


def curriculum(env,env_ids):
    t=env.scene.terrain
    if hasattr(env,'_hs_requested'):
        ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
        ratio=env._hs_progress[ids]/env._hs_requested[ids].clamp_min(.1)
        moving=env._hs_requested[ids]>1.
        survived=env.termination_manager.time_outs[ids]
        ramp=slope_envs(env)[ids]
        up=ramp&moving&survived&(ratio>.7)&(env._hs_traverse[ids]>4.9)
        up &= t.terrain_levels[ids]<t.max_terrain_level-1
        down=ramp&moving&((ratio<.35)|~survived)
        t.update_env_origins(ids,up,down)
    return t.terrain_levels[slope_envs(env)].float().mean()


def apply(cfg):
    cfg.humoslope_revision='v3';cfg.humoslope_revision_detail=REVISION_DETAIL
    cfg.scene.terrain.terrain_generator.num_cols=20
    cfg.scene.terrain.max_init_terrain_level=2
    # Keep simple curriculum tracks (.4/.3/.3), no fixed-grade columns inflating levels.
    cfg.rewards=baseline.BodyRewardsCfg()
    cfg.rewards.track_lin_vel_xy=RewTerm(func=track_velocity,weight=1.)
    cfg.rewards.track_ang_vel_z=RewTerm(func=track_yaw,weight=1.)
    cfg.rewards.base_linear_velocity=RewTerm(func=normal_velocity,weight=-.5)
    cfg.rewards.base_height=RewTerm(func=height_band,weight=-2.,params=baseline.BodyRewardsCfg().base_height.params)
    cfg.rewards.feet_flat=RewTerm(func=feet_alignment,weight=-.3,
        params={'asset_cfg':baseline.BodyRewardsCfg().feet_flat.params['asset_cfg']})
    cfg.rewards.v3_diagnostics=RewTerm(func=Diagnostics,weight=1.)
    cfg.events.reset_base.func=reset_base
    cfg.commands.base_velocity.class_type=StratifiedCommand
    cfg.curriculum.terrain_levels=CurrTerm(func=curriculum)
    # Cover flat low-friction conditions without making all steep ramps infeasible:
    # per-terrain material ranges are assigned once by the startup wrapper below.
    cfg.events.physics_material.func=terrain_material


from isaaclab.envs.mdp.events import randomize_rigid_body_material as MaterialRandomizer


class TerrainMaterial(MaterialRandomizer):
    def __call__(self,env,env_ids,static_friction_range,dynamic_friction_range,restitution_range,num_buckets,asset_cfg,make_consistent=False):
        ids=torch.arange(env.num_envs,device=env.device) if env_ids is None else torch.as_tensor(env_ids,device=env.device)
        ramp=slope_envs(env)[ids]
        # MaterialRandomizer pre-samples buckets in __init__; use two independent instances.
        if not hasattr(self,'flat_randomizer'):
            # The manager replaces cfg.func with this live instance (holding USD).
            # Copy parameters only, never recursively copy the simulation.
            flat_cfg=copy.copy(self.cfg)
            flat_cfg.func=MaterialRandomizer
            flat_cfg.params=copy.deepcopy(self.cfg.params)
            flat_cfg.params.update(static_friction_range=(.1,1.3),dynamic_friction_range=(.1,1.3))
            self.flat_randomizer=MaterialRandomizer(flat_cfg,env)
        if (~ramp).any():
            self.flat_randomizer(env,ids[~ramp],(.1,1.3),(.1,1.3),restitution_range,num_buckets,asset_cfg,make_consistent)
        if ramp.any():
            super().__call__(env,ids[ramp],static_friction_range,dynamic_friction_range,restitution_range,num_buckets,asset_cfg,make_consistent)


terrain_material=TerrainMaterial
