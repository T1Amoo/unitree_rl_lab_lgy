"""V3 progress repair: deterministic gate and signed, windowed locomotion objectives."""
import json
from pathlib import Path
import torch
from isaaclab.utils import configclass
from ..w1196_v3_flatspawn import mdp as base
from .reward_math import MotionWindow,concave_tracking
from .gate import validate_gate


def window(env):
    if not hasattr(env,'_progress_window'):
        r=env.scene['robot'].data
        env._progress_window=MotionWindow(r.root_pos_w,r.heading_w,env.step_dt)
    return env._progress_window


def account(env):
    r=env.scene['robot'].data;w=window(env)
    w.advance(env.common_step_counter,r.root_pos_w,r.heading_w,
              env.command_manager.get_command('base_velocity'),base.course_mask(env),env._course_heading)
    return w


def course_coordinates(env):
    delta=env.scene['robot'].data.root_pos_w[:,:2]-env.scene.terrain.env_origins[:,:2]
    h=getattr(env,'_course_heading',env.scene['robot'].data.heading_w);c,s=torch.cos(h),torch.sin(h)
    return delta[:,0]*c+delta[:,1]*s,-delta[:,0]*s+delta[:,1]*c


class ProgressVelocityCommand(base.FlatStartVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Called after the old command's reward has been settled.
        if hasattr(self._env,'_progress_window'):
            r=self.robot.data
            self._env._progress_window.reset(env_ids,r.root_pos_w,r.heading_w)

    def _update_metrics(self):
        super()._update_metrics()
        env=self._env;course=base.course_mask(env)
        along,_=course_coordinates(env)
        self.metrics['course_signed_progress_m']=along*course*env.num_envs/course.sum().clamp(min=1)
        if hasattr(env,'_progress_window'):
            actual,desired=env._progress_window.velocities()
            self.metrics['window_xy_error_m_s']=(actual[:,:2]-desired[:,:2]).norm(dim=1)


@configclass
class ProgressVelocityCommandCfg(base.FlatStartVelocityCommandCfg):
    class_type=ProgressVelocityCommand


def reset_progress(env,env_ids):
    base.reset_flat_start(env,env_ids)
    r=env.scene['robot'].data
    window(env).reset(env_ids,r.root_pos_w,r.heading_w)


def tracking_xy(env):
    actual,desired=account(env).velocities()
    moving=env.command_manager.get_command('base_velocity').norm(dim=1)>=1e-6
    return torch.where(moving,concave_tracking(actual[:,:2],desired[:,:2],.3),base.tracking_xy(env))


def tracking_yaw(env):
    actual,desired=account(env).velocities()
    moving=env.command_manager.get_command('base_velocity').norm(dim=1)>=1e-6
    return torch.where(moving,concave_tracking(actual[:,2:3],desired[:,2:3],.6),base.tracking_yaw(env))


def signed_course_progress(env):
    w=account(env);h=env._course_heading
    direction=torch.stack((torch.cos(h),torch.sin(h)),dim=1)
    # No abs(), positive clipping, or policy-controlled posture/contact multiplier.
    return (w.delta*direction).sum(1)/(env.step_dt*.3)*base.course_mask(env)


def motion_window_observation(env):
    # Observation follows command resampling; do not advance history here.
    return window(env).observation(env.scene['robot'].data.heading_w)


def external_gate(env):
    step=env.common_step_counter
    if getattr(env,'_gate_read_step',-10000)+240<=step:
        result=(0.,-1.,False)
        try:
            report=json.loads(Path(env.cfg.standing_gate_file).read_text())
            manifest=Path(env.cfg.standing_gate_file).parent/'checkpoints'/f"{int(report['iteration'])}.json"
            registered=json.loads(manifest.read_text())
            if any(report[k]!=registered[k] for k in ('iteration','run_id','source_id','checkpoint','checkpoint_sha256')):
                raise ValueError('Evaluation does not match the registered immutable checkpoint')
            result=validate_gate(report,env.cfg.standing_gate_run_id,env.cfg.standing_gate_source_id,
                                 step//24,env.cfg.standing_gate_max_age_updates)
        except (OSError,ValueError,TypeError,KeyError,OverflowError):pass
        env._external_gate=result;env._gate_read_step=step
    return getattr(env,'_external_gate',(0.,-1.,False))


def terrain_curriculum(env,env_ids):
    terrain=env.scene.terrain
    ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    course=base.course_mask(env)[ids]
    along,lateral=course_coordinates(env)
    failed=env.termination_manager.terminated[ids]
    success=(along[ids]>=4.4)&(lateral[ids].abs()<1.5)&~failed
    fraction,age,valid=external_gate(env)
    cap=min(9,max(0,int(env.common_step_counter//(2000*24))))
    promoted=success&course&(fraction>=.6)&valid
    levels=terrain.terrain_levels[ids]+promoted.long()-(failed&course).long()
    terrain.terrain_levels[ids]=torch.where(course,levels.clamp(0,cap),0)
    terrain.env_origins[ids]=terrain.terrain_origins[terrain.terrain_levels[ids],terrain.terrain_types[ids]]
    return {'level':terrain.terrain_levels.float().mean(),'allowed_level':float(cap),
            'external_stand_pass_fraction':fraction,'external_gate_age_updates':age,'external_gate_valid':float(valid),
            'course_success':(success&course).sum()/course.sum().clamp(min=1),
            'course_attempts':course.sum(),'course_completed':(success&course).sum()}


def course_complete(env):
    along,lateral=course_coordinates(env)
    return base.course_mask(env)&(along>=4.4)&(lateral.abs()<1.5)
