"""Fresh V3 training with isolated checkpoint evaluations; no resume path."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from common import ROOT,source_fingerprint,source_files,atomic_json
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--num_envs',type=int,default=4096);p.add_argument('--seed',type=int,default=42)
p.add_argument('--max_iterations',type=int,default=50000)
p.add_argument('--run_name',default='v3_progress_scratch_seed42')
p.add_argument('--log_root',type=Path,default=Path('logs/rsl_rl/w1196_v3_flatspawn_implicit'))
p.add_argument('--eval_interval',type=int,default=500)
p.add_argument('--wait_for_eval',action='store_true',help='Smoke validation only: await an independent worker result')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if min(a.num_envs,a.max_iterations,a.eval_interval)<1:p.error('Positive counts required')
app=AppLauncher(a).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196V2EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.body_env_cfg import W1196V3ProgressEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.agents import W1196V3ProgressPPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.mdp import external_gate

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True


def main():
    cfg=W1196V3ProgressEnvCfg();original=W1196V2EnvCfg();agent=W1196V3ProgressPPORunnerCfg()
    assert cfg.scene.robot.to_dict()==original.scene.robot.to_dict()
    assert cfg.actions.to_dict()==original.actions.to_dict()
    assert cfg.events.physics_material.to_dict()==original.events.physics_material.to_dict()
    assert cfg.events.add_base_mass.to_dict()==original.events.add_base_mass.to_dict()
    assert all(x.class_type.__name__=='ImplicitActuator' for x in cfg.scene.robot.actuators.values())
    assert not hasattr(cfg.events,'joint_zero_bias') and agent.resume is False
    cfg.scene.num_envs=a.num_envs;cfg.seed=agent.seed=a.seed;cfg.sim.device=agent.device=a.device
    agent.max_iterations=a.max_iterations;agent.run_name=a.run_name
    if a.num_envs<4096:cfg.scene.terrain.terrain_generator.num_cols=4
    run=a.log_root.resolve()/(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+'_'+a.run_name)
    run.mkdir(parents=True,exist_ok=False)
    source_id,hashes=source_fingerprint();gate_dir=run/'standing_gate';gate_dir.mkdir()
    cfg.standing_gate_file=str(gate_dir/'latest.json');cfg.standing_gate_run_id=run.name
    cfg.standing_gate_source_id=source_id
    print('[INFO] V3 scratch run: '+str(run),flush=True)
    atomic_json(run/'source_hashes.json',{'source_id':source_id,'sha256':hashes})
    with tarfile.open(run/'frozen_source.tar.gz','w:gz') as archive:
        for path in source_files():archive.add(path,arcname=str(path.relative_to(ROOT)))
    env=gym.make('Unitree-W1196-Velocity-V3-Progress',cfg=cfg)
    worker=None;worker_log=None
    try:
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        obs=wrapped.get_observations()
        assert obs['policy'].shape==(a.num_envs,705) and obs['critic'].shape==(a.num_envs,3742)
        class EvaluatedRunner(OnPolicyRunner):
            def save(self,path,infos=None):
                super().save(path,infos)
                iteration=self.current_learning_iteration
                if iteration%a.eval_interval:return
                manifest=gate_dir/'checkpoints'/f'{iteration}.json'
                if manifest.exists():return  # Final save may reuse an iteration; evaluation snapshot is immutable.
                snapshot=gate_dir/'checkpoints'/f'model_{iteration}.pt'
                snapshot.parent.mkdir(parents=True,exist_ok=True)
                with snapshot.open('xb') as dst,Path(path).open('rb') as src:shutil.copyfileobj(src,dst)
                request={'run_id':run.name,'source_id':source_id,'iteration':iteration,
                         'checkpoint':str(snapshot),'checkpoint_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest()}
                atomic_json(manifest,request);atomic_json(gate_dir/'request.json',request)

            def log(self,locs,*args,**kwargs):
                super().log(locs,*args,**kwargs)
                fraction,age,valid=external_gate(env.unwrapped)
                for name,value in [('standing_pass_fraction',fraction),('gate_age_updates',age),('gate_valid',float(valid))]:
                    self.writer.add_scalar('Evaluation/'+name,value,self.current_learning_iteration)

        runner=EvaluatedRunner(wrapped,agent.to_dict(),log_dir=str(run),device=a.device)
        assert runner.current_learning_iteration==0 and not runner.alg.optimizer.state_dict()['state']
        assert torch.allclose(runner.alg.policy.std,torch.full_like(runner.alg.policy.std,.3))
        def bound_exploration(optimizer,args,kwargs):
            with torch.no_grad():runner.alg.policy.std.clamp_(.05,.8)
        runner.alg.optimizer.register_step_post_hook(bound_exploration)
        initial_state={k:v.detach().cpu().clone() for k,v in runner.alg.policy.state_dict().items()}
        torch.save({'model_state_dict':initial_state,'optimizer_state_dict':runner.alg.optimizer.state_dict(),
                    'iter':0,'infos':{'phase':'before_first_update'}},run/'initial_state.pt')
        initial_hash=hashlib.sha256((run/'initial_state.pt').read_bytes()).hexdigest()
        provenance={'task':'Unitree-W1196-Velocity-V3-Progress','initialization':'random','resume':False,
                    'loaded_checkpoint':None,'optimizer_state_entries_at_start':0,'initial_iteration':0,
                    'initial_state_sha256':initial_hash,'initial_learning_rate':agent.algorithm.learning_rate,
                    'initial_action_noise_std':.3,'std_bounds':[.05,.8],'num_envs':a.num_envs,'target_updates':a.max_iterations,
                    'actor_dim':705,'critic_dim':3742,'actuators':'original ImplicitActuator unchanged',
                    'encoder_zero_bias':False,'source_id':source_id,'standing_gate':'independent process, deterministic actions, noisy observations',
                    'gate_interval_updates':a.eval_interval,'run':str(run)}
        atomic_json(run/'scratch_provenance.json',provenance)
        dump_yaml(str(run/'params/env.yaml'),cfg);dump_yaml(str(run/'params/agent.yaml'),agent)
        export_deploy_cfg(env.unwrapped,str(run),policy_action_clip=agent.clip_actions)
        worker_log=(gate_dir/'worker.log').open('w')
        ticks=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]
        worker=subprocess.Popen([sys.executable,str(ROOT/'tools/w1196_v3_progress/gate_worker.py'),
                                 '--directory',str(gate_dir),'--parent-pid',str(os.getpid()),'--parent-start',ticks,
                                 '--device',a.device],cwd=ROOT,stdout=worker_log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(run/'runtime.json',{'trainer_pid':os.getpid(),'gate_worker_pid':worker.pid,
                    'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'trainer_start_ticks':ticks,
                    'gate_worker_start_ticks':Path(f'/proc/{worker.pid}/stat').read_text().rsplit(') ',1)[1].split()[19]})
        print('[VERIFIED V3 SCRATCH] '+json.dumps(provenance),flush=True)
        runner.add_git_repo_to_log(__file__)
        runner.learn(num_learning_iterations=a.max_iterations,init_at_random_ep_len=False)
        assert runner.current_learning_iteration+1==a.max_iterations
        assert all(torch.isfinite(t).all() for t in runner.alg.policy.state_dict().values())
        if a.wait_for_eval:
            deadline=time.monotonic()+180
            while not (gate_dir/'latest.json').exists() and time.monotonic()<deadline:
                if worker.poll() is not None:raise RuntimeError('Evaluation worker exited')
                time.sleep(.2)
            report=json.loads((gate_dir/'latest.json').read_text())
            assert report['status']=='complete',report
        atomic_json(run/'completed.json',{'completed_updates':a.max_iterations,'finite_model':True})
        if runner.writer:runner.writer.flush();runner.writer.close()
        print('[COMPLETED] '+str(run),flush=True)
    finally:
        if worker is not None:
            try:os.killpg(worker.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:worker.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        if worker_log:worker_log.close()
        env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
