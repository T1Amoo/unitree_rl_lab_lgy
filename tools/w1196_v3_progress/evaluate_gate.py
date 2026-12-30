"""Separate-process, deterministic standing evaluation; never touches PPO state."""
import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from common import source_fingerprint,atomic_json
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--request',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
request=json.loads(a.request.read_text());checkpoint=Path(request['checkpoint'])
assert source_fingerprint()[0]==request['source_id'],'Task source changed after request'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==request['checkpoint_sha256']
app=AppLauncher(a).app

import torch
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.body_env_cfg import W1196V3ProgressEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.agents import W1196V3ProgressPPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn.mdp import course_mask


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cfg=W1196V3ProgressEnvCfg();cfg.scene.num_envs=128
    cfg.scene.terrain.terrain_generator.num_cols=4;cfg.sim.device=a.device;cfg.seed=20261105
    assert cfg.observations.policy.enable_corruption
    env=gym.make('Unitree-W1196-Velocity-V3-Progress',cfg=cfg).unwrapped
    try:
        env.common_step_counter=request['iteration']*24
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=5.)
        agent=W1196V3ProgressPPORunnerCfg();agent.device=a.device
        runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=a.device)
        state=torch.load(checkpoint,map_location=a.device,weights_only=False)['model_state_dict']
        # Actor-only loading also permits the old 3735D critic checkpoint as a regression probe.
        actor={k:v for k,v in state.items() if not k.startswith('critic')}
        missing,unexpected=torch.nn.Module.load_state_dict(runner.alg.policy,actor,strict=False)
        assert not unexpected and all(k.startswith('critic') for k in missing)
        policy=runner.get_inference_policy();obs=wrapped.get_observations()
        ids=torch.arange(env.num_envs,device=env.device);stand=(~course_mask(env))&(ids%2==0)
        assert int(stand.sum())>=32
        failed=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
        longest=torch.zeros(env.num_envs,device=env.device)
        for _ in range(500):
            obs,_,_,_=wrapped.step(policy(obs))
            failed|=env.termination_manager.terminated
            longest=torch.maximum(longest,env._stand_longest)
        passed=(longest>=3.)&~failed
        report={**request,'status':'complete','action_sampling':'deterministic','observation_noise':True,
                'standing_envs':int(stand.sum()),'duration_s':10.,'seed':20261105,
                'stand_3s_pass_fraction':float(passed[stand].float().mean()),
                'standing_fall_fraction':float(failed[stand].float().mean()),
                'mean_longest_still_s':float(longest[stand].mean()),
                'actor_dim':705,'critic_dim':3742,'isolated_from_training':True}
        atomic_json(a.output,report);print('[STANDING EVALUATION] '+json.dumps(report),flush=True)
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
