"""Resume V3 PPO on 2048 local environments, retaining global curriculum progress."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/w1196_v3_progress'))
from common import atomic_json,source_fingerprint
sys.path.insert(0,str(ROOT/'tools/w1196_v2'))
from finetune_state import restore
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--iteration',type=int,required=True)
p.add_argument('--terrain-level',type=int,required=True)
p.add_argument('--source-id',required=True)
p.add_argument('--num_envs',type=int,default=2048)
p.add_argument('--max_iterations',type=int,default=50000)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--gate-device',default='cpu')
p.add_argument('--wait-for-eval',action='store_true')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
assert source_fingerprint()[0]==a.source_id
assert a.max_iterations>a.iteration+1
assert 0<=a.terrain_level<=min(9,(a.iteration+1)//2000)
app=AppLauncher(a).app
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.body_env_cfg import W1196V3ProgressEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.agents import W1196V3ProgressPPORunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_progress.mdp import external_gate
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn.mdp import course_mask

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True


def main():
    a.output.mkdir(parents=True,exist_ok=False);run=a.output.resolve()
    cfg=W1196V3ProgressEnvCfg();agent=W1196V3ProgressPPORunnerCfg()
    cfg.scene.num_envs=a.num_envs;cfg.scene.terrain.terrain_generator.num_cols=4
    cfg.seed=agent.seed=42;cfg.sim.device=agent.device=a.device
    agent.max_iterations=a.max_iterations;agent.resume=True
    gate=run/'standing_gate';gate.mkdir()
    cfg.standing_gate_file=str(gate/'latest.json');cfg.standing_gate_run_id=run.name
    cfg.standing_gate_source_id=a.source_id
    env=gym.make('Unitree-W1196-Velocity-V3-Progress',cfg=cfg).unwrapped
    worker=None;worker_log=None
    try:
        env.common_step_counter=(a.iteration+1)*24
        course=course_mask(env)
        env.scene.terrain.terrain_levels[:]=torch.where(course,a.terrain_level,0)
        env.scene.terrain.env_origins[:]=env.scene.terrain.terrain_origins[
            env.scene.terrain.terrain_levels,env.scene.terrain.terrain_types]
        env.reset()
        assert torch.all(env.scene.terrain.terrain_levels[course]==a.terrain_level)
        wrapped=CheckedRslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        obs=wrapped.get_observations()
        assert obs['policy'].shape==(a.num_envs,705) and obs['critic'].shape==(a.num_envs,3742)

        def publish(path,iteration):
            manifest=gate/'checkpoints'/f'{iteration}.json'
            if manifest.exists():return
            snapshot=gate/'checkpoints'/f'model_{iteration}.pt';snapshot.parent.mkdir(exist_ok=True)
            with snapshot.open('xb') as dst,Path(path).open('rb') as src:shutil.copyfileobj(src,dst)
            request=dict(run_id=run.name,source_id=a.source_id,iteration=iteration,
                         checkpoint=str(snapshot),checkpoint_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
            atomic_json(manifest,request);atomic_json(gate/'request.json',request)

        class EvaluatedRunner(OnPolicyRunner):
            def save(self,path,infos=None):
                super().save(path,infos)
                if self.current_learning_iteration%500==0:publish(path,self.current_learning_iteration)

            def log(self,locs,*args,**kwargs):
                super().log(locs,*args,**kwargs)
                fraction,age,valid=external_gate(env)
                for key,value in [('standing_pass_fraction',fraction),('gate_age_updates',age),('gate_valid',float(valid))]:
                    self.writer.add_scalar('Evaluation/'+key,value,self.current_learning_iteration)

        runner=EvaluatedRunner(wrapped,agent.to_dict(),log_dir=str(run),device=a.device)
        provenance=restore(runner,a.checkpoint,a.iteration)
        provenance['first_continuation_iteration']=provenance.pop('first_finetune_iteration')
        def bound_exploration(optimizer,args,kwargs):
            with torch.no_grad():runner.alg.policy.std.clamp_(.05,.8)
        runner.alg.optimizer.register_step_post_hook(bound_exploration)
        provenance.update(task='Unitree-W1196-Velocity-V3-Progress',num_envs=a.num_envs,
            source_id=a.source_id,terrain_start_level=a.terrain_level,global_step_counter=env.common_step_counter,
            original_v3_rewards_and_actuators=True,encoder_zero_bias=False,gate_device=a.gate_device,
            environment_episodes_restarted=True,
            terrain_state_note='Per-environment simulator state is not stored in PPO checkpoints; starting course level reconstructed from migration status, then original curriculum continues.',
            target_global_iterations=a.max_iterations,
            resume_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        atomic_json(run/'continuation_provenance.json',provenance)
        dump_yaml(str(run/'params/env.yaml'),cfg);dump_yaml(str(run/'params/agent.yaml'),agent)
        export_deploy_cfg(env,str(run),policy_action_clip=agent.clip_actions)
        publish(a.checkpoint,a.iteration)
        worker_log=(gate/'worker.log').open('w')
        ticks=Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19]
        worker=subprocess.Popen([sys.executable,str(ROOT/'tools/w1196_v3_progress/gate_worker.py'),
            '--directory',str(gate),'--parent-pid',str(os.getpid()),'--parent-start',ticks,
            '--device',a.gate_device],cwd=ROOT,stdout=worker_log,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(run/'runtime.json',dict(trainer_pid=os.getpid(),trainer_start_ticks=ticks,
            boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),gate_worker_pid=worker.pid,
            gate_worker_start_ticks=Path(f'/proc/{worker.pid}/stat').read_text().rsplit(') ',1)[1].split()[19]))
        print('[VERIFIED V3 CONTINUATION] '+json.dumps(provenance),flush=True)
        runner.learn(num_learning_iterations=a.max_iterations-runner.current_learning_iteration,init_at_random_ep_len=False)
        assert runner.current_learning_iteration+1==a.max_iterations
        assert all(torch.isfinite(t).all() for t in runner.alg.policy.state_dict().values())
        if a.wait_for_eval:
            deadline=time.monotonic()+240
            while not (gate/'latest.json').exists() and time.monotonic()<deadline:time.sleep(.2)
            assert json.loads((gate/'latest.json').read_text())['status']=='complete'
        atomic_json(run/'completed.json',dict(completed_updates=a.max_iterations,finite_model=True))
        if runner.writer:runner.writer.flush();runner.writer.close()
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
        if a.output.exists():atomic_json(a.output/'failure.json',dict(error=traceback.format_exc()))
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    else:sys.stdout.flush();app.close()
