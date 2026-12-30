"""Actual Isaac reset/reward/mirror/external-gate validation, without policy training."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from common import atomic_json
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a).app
import torch
import gymnasium as gym
from tensordict import TensorDict
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196V2EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.body_env_cfg import W1196V3ProgressEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress import mdp
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.symmetry import compute_symmetric_states


@torch.inference_mode()
def main():
    cfg=W1196V3ProgressEnvCfg();original=W1196V2EnvCfg()
    assert cfg.scene.robot.to_dict()==original.scene.robot.to_dict()
    assert cfg.actions.to_dict()==original.actions.to_dict()
    cfg.scene.num_envs=64;cfg.scene.terrain.terrain_generator.num_cols=4;cfg.sim.device=a.device;cfg.seed=42
    folder=a.output.parent/'synthetic_gate_fixture'
    cfg.standing_gate_file=str(folder/'latest.json');cfg.standing_gate_run_id='validation';cfg.standing_gate_source_id='synthetic'
    env=gym.make('Unitree-W1196-Velocity-V3-Progress',cfg=cfg).unwrapped
    try:
        obs,_=env.reset()
        assert obs['policy'].shape==(64,705) and obs['critic'].shape==(64,3742)
        obs=TensorDict(obs,batch_size=[64]);actions=torch.randn(64,12,device=env.device)
        first,af=compute_symmetric_states(obs=obs,actions=actions)
        second,asecond=compute_symmetric_states(obs=first[64:],actions=af[64:])
        for key in obs.keys():torch.testing.assert_close(second[key][64:],obs[key])
        torch.testing.assert_close(asecond[64:],actions)
        failures=0;max_delta=0.
        for step in range(500):
            obs,reward,done,truncated,_=env.step(torch.zeros(64,12,device=env.device))
            failures+=int(done.sum());assert torch.isfinite(reward).all()
            max_delta=max(max_delta,float(env._progress_window.delta.abs().max()))
        assert failures==0
        # Reset must clear a large world teleport rather than paying a displacement reward.
        previous_origins=env.scene.terrain.env_origins.clone()
        env.scene.terrain.env_origins[0,:2]+=100.
        env.reset()
        _,reward,_,_,_=env.step(torch.zeros(64,12,device=env.device))
        assert float(env._progress_window.delta[0].abs().max())<.02
        assert torch.isfinite(reward).all()
        env.scene.terrain.env_origins[:]=previous_origins
        env.reset();env.common_step_counter=2000*24
        ids=torch.arange(64,device=env.device);course=mdp.base.course_mask(env)
        robot=env.scene['robot'];root=robot.data.root_pos_w.clone()
        h=env._course_heading;direction=torch.stack((torch.cos(h),torch.sin(h)),dim=1)
        robot.data.root_pos_w[:,:2]=env.scene.terrain.env_origins[:,:2]-4.5*direction
        assert not mdp.course_complete(env).any()
        robot.data.root_pos_w[:,:2]=env.scene.terrain.env_origins[:,:2]+4.5*direction
        assert mdp.course_complete(env)[course].all()
        env.termination_manager._terminated_buf.zero_()
        mdp.terrain_curriculum(env,ids)
        assert (env.scene.terrain.terrain_levels==0).all(),'Missing evaluation must freeze promotion'
        fixture={'status':'complete','run_id':'validation','source_id':'synthetic','iteration':2000,
                 'checkpoint':'synthetic_fixture_only','checkpoint_sha256':'a'*64,'stand_3s_pass_fraction':1.,
                 'action_sampling':'deterministic','observation_noise':True,'standing_envs':32,'duration_s':10.}
        atomic_json(folder/'checkpoints/2000.json',fixture)
        atomic_json(folder/'latest.json',{**fixture,'checkpoint_sha256':'b'*64})
        env._gate_read_step=-10000;mdp.terrain_curriculum(env,ids)
        assert (env.scene.terrain.terrain_levels==0).all(),'Unregistered model hash must freeze promotion'
        atomic_json(folder/'latest.json',fixture);env._gate_read_step=-10000
        mdp.terrain_curriculum(env,ids)
        assert (env.scene.terrain.terrain_levels[course]==1).all()
        assert (env.scene.terrain.terrain_levels[~course]==0).all()
        env.termination_manager._terminated_buf[course]=True
        mdp.terrain_curriculum(env,ids)
        assert (env.scene.terrain.terrain_levels==0).all()
        result={'status':'PASS','num_envs':64,'nominal_pd_duration_s':10.,'nominal_pd_falls':failures,
                'actor_dim':705,'critic_dim':3742,'original_robot_and_actions_unchanged':True,
                'nominal_step_displacement_max_m':max_delta,'large_reset_teleport_excluded':True,
                'mirror_involution':True,'wrong_way_course_rejected':True,
                'external_gate_missing_and_wrong_hash_closed':True,'registered_gate_promotion_and_fall_demotion':True}
        atomic_json(a.output,result);print('[VALIDATION] '+json.dumps(result),flush=True)
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
