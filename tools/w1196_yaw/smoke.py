"""Small CPU IsaacLab integration test; no live trainer or robot touched."""
import argparse
import json
from pathlib import Path
import sys
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--variant',choices=['v10','v11'],required=True)
p.add_argument('--output',type=Path,required=True)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a).app
import torch
import unitree_rl_lab.tasks
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'w1196_v8'))
from w1196_yaw.configuration import configure
from w1196_yaw.validation import verify
from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.body_env_cfg import W1196V8EnvCfg,apply_pace
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env import W1196V6Env
from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.body_env_cfg import configure_randomization
from unitree_rl_lab.tasks.locomotion.robots.w1196_yaw import runtime
root=Path(__file__).resolve().parents[2]
torch.set_num_threads(2)
cfg=W1196V8EnvCfg();configure_randomization(cfg,'colleague')
apply_pace(cfg,root/'deploy/policies/w1196_walk_v8_flat_49500/pace_parameters.json')
cfg.scene.num_envs=16;cfg.sim.device=a.device;cfg.seed=42
if a.variant=='v10':
    flat=cfg.scene.terrain.terrain_generator.sub_terrains['flat'].copy();flat.proportion=1.
    cfg.scene.terrain.terrain_generator.sub_terrains={'flat':flat}
    from w1196_v10.configuration import configure as base_configure
    base_configure(cfg,posture_revision=True)
    package='w1196_run_v10_footsep_22700'
else:
    from w1196_v11.configuration import configure as base_configure
    base_configure(cfg,forward_max=.3)
    # Small grid preserves all standard terrain families without a large smoke scene.
    cfg.scene.terrain.terrain_generator.num_rows=2
    cfg.scene.terrain.terrain_generator.num_cols=10
    package='w1196_v11_speed03_69600'
cfg.scene.terrain.terrain_generator.num_rows=2
cfg.scene.terrain.terrain_generator.num_cols=10
contract=configure(cfg,yaw=True,friction=True)
env=W1196V6Env(cfg=cfg)
try:
    env.reset();result=verify(env,contract)
    actor=torch.jit.load(str(root/'deploy/policies'/package/'exported/policy.pt'),map_location=a.device).eval()
    obs,_=env.reset()
    if a.variant=='v10':
        a.output.mkdir(parents=True,exist_ok=True)
        env.command_manager.get_term('base_velocity').activate(a.output)
    seen_valid=0;maximum=0.;resets=0
    with torch.inference_mode():
        for step in range(180):
            action=actor(obs['policy'])
            obs,reward,terminated,truncated,info=env.step(action)
            assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
            # Read the reward-time cache, do not insert samples after command update.
            error,valid=env._w1196_heading_history['result']
            seen_valid+=int(valid.sum());resets+=int((terminated|truncated).sum())
            maximum=max(maximum,float(runtime.net_yaw_cost(error,valid).max()))
            if step==90:
                env._reset_idx(torch.tensor([0,2],device=env.device))
                assert not env._w1196_heading_history['history'].primed[[0,2]].any()
                # Recompute observations after explicit test reset.
                obs=env.observation_manager.compute()
    assert seen_valid>0,'No complete cycle window observed'
    result.update(variant=a.variant,steps=180,envs=16,device=a.device,
        valid_cycle_samples=seen_valid,max_net_yaw_cost=maximum,episode_resets=resets,
        contract=contract,finite_policy_rollout=True,actual_partial_history_reset=True,
        physical_scene='reduced 2x10 tile grid; V10 flat, V11 all configured families')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print('YAW_FRICTION_SMOKE_PASS',a.variant,seen_valid,resets)
finally:
    env.close();app.close()
