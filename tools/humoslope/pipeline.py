"""Cloud HumoSlope v1 supervisor: evidence-based Stage I -> II transition.

Only controls children it started. Pauses Stage I for isolated evaluations;
resumes it on a failed evaluation/calibration. No robot or existing-run access.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]


def cells():
    # Thresholds are W1196 engineering admission criteria, not paper constants.
    result = []
    for grade, success, error in [(0, .90, .18), (5, .80, .20), (10, .70, .20), (15, .50, .24)]:
        for profile in (['ridge'] if grade == 0 else ['ridge', 'trough']):
            result.append(dict(grade=grade, profile=profile, speed=.3,
                               min_success=success, max_velocity_rmse=error))
    result += [dict(grade=0, profile='ridge', speed=.5, min_success=.90, max_velocity_rmse=.22),
               dict(grade=10, profile='ridge', speed=.5, min_success=.60, max_velocity_rmse=.28)]
    return result


def cell_pass(report, cell):
    """Require complete trials and finite diagnostics, not just a high reward."""
    if (report.get('grade_deg') != cell['grade'] or report.get('profile') != cell['profile']
            or report.get('command_speed') != cell['speed'] or report.get('friction') != .6):
        return False
    if report.get('num_trials') != 32 or len(report.get('trials', [])) != 32:
        return False
    for field in ('success_rate', 'velocity_rmse_mps', 'mean_max_distance_m'):
        if not math.isfinite(report.get(field, float('nan'))):
            return False
    for trial in report['trials']:
        for field in ('joint_rmse_deg', 'tilt_omega_rms', 'yaw_tracking_rmse', 'peak_knee_torque_nm'):
            if not math.isfinite(trial.get(field, float('nan'))):
                return False
    return (report['success_rate'] >= cell['min_success']
            and report['velocity_rmse_mps'] <= cell['max_velocity_rmse'])


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


class Pipeline:
    def __init__(self, args):
        self.a = args
        self.root = args.output.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.lock = (self.root/'supervisor.lock').open('w')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.child = None
        self.log = None
        self.state = dict(experiment='humoslope_v1', status='starting', stage=1,
                          pid=os.getpid(), started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          num_envs=args.num_envs, seed=42, save_interval=100,
                          max_iterations_per_stage=args.iterations, evaluation_interval=args.eval_interval,
                          minimum_stage1_iterations=args.min_stage1, required_consecutive_passes=2,
                          initial_actor=str(args.checkpoint.resolve()),
                          pace_package=str(args.pace_package.resolve()), criteria=cells(),
                          criteria_scope='Longitudinal held-out tracks; no claim of all-direction or hardware acceptance',
                          checks=[], consecutive_passes=0)
        write(self.root/'plan.json', self.state)
        self.save()

    def save(self, **kwargs):
        self.state.update(kwargs, updated_epoch=time.time())
        write(self.root/'status.json', self.state)

    def command(self, mode, stage, output, checkpoint, *extra):
        return [sys.executable, '-u', str(ROOT/'tools/humoslope/run.py'),
                '--mode', mode, '--stage', str(stage), '--pace-package', str(self.a.pace_package.resolve()),
                '--checkpoint', str(checkpoint.resolve()), '--output', str(output),
                '--headless', '--device', 'cuda:0', *map(str, extra)]

    def launch_train(self, stage, checkpoint, fit=None):
        output = self.root/f'stage{stage}'
        extra = ['--num-envs', self.a.num_envs, '--iterations', self.a.iterations]
        if fit: extra += ['--swing-fit', fit]
        cmd = self.command('train', stage, output, checkpoint, *extra)
        self.log = (self.root/f'stage{stage}.log').open('w')
        self.child = subprocess.Popen(cmd, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        self.save(status='training', stage=stage, training_pid=self.child.pid, command=cmd, run=str(output))
        return output

    def stop_child(self):
        if self.child and self.child.poll() is None:
            # Kit can ignore SIGTERM. The selected fully saved checkpoint is the
            # transition input; unsaved in-flight updates are deliberately unused.
            self.child.send_signal(signal.SIGCONT)
            self.child.terminate()
            try: self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.child.kill(); self.child.wait(timeout=30)
        if self.log: self.log.close()

    def auxiliary(self, cmd, output, expected, timeout=1800):
        with output.with_suffix('.log').open('w') as log:
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        if result.returncode or not (output/expected).exists() or (output/'failure.json').exists():
            raise RuntimeError(f'Auxiliary failed: {output}; return code {result.returncode}')

    def assess(self, checkpoint, index):
        checkdir = self.root/'checks'/f'{index:06d}'
        checkdir.mkdir(parents=True)
        report = dict(iteration=index, checkpoint=str(checkpoint),
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), cells=[])
        # Different seeds at consecutive checks prevent one lucky fixed episode
        # population from being the only transition evidence.
        seed = 42 + len(self.state['checks'])
        for i, cell in enumerate(cells()):
            output = checkdir/f'cell_{i}'
            self.save(status='evaluating', evaluation_iteration=index, evaluation_cell=i)
            cmd = self.command('evaluate', 1, output, checkpoint, '--num-envs', 32,
                               '--seed', seed, '--eval-grade', cell['grade'], '--eval-profile', cell['profile'],
                               '--eval-speed', cell['speed'], '--eval-friction', .6)
            self.auxiliary(cmd, output, 'evaluation.json')
            result = json.loads((output/'evaluation.json').read_text())
            passed = cell_pass(result, cell)
            report['cells'].append(dict(criteria=cell, passed=passed,
                success_rate=result['success_rate'], velocity_rmse_mps=result['velocity_rmse_mps'],
                result=str(output/'evaluation.json')))
            # Failed cells are sufficient to continue Stage I; no need to spend
            # GPU time on the rest before the policy meets this prerequisite.
            if not passed: break
        report['passed'] = len(report['cells']) == len(cells()) and all(c['passed'] for c in report['cells'])
        write(checkdir/'decision.json', report)
        return report

    def calibrate(self, checkpoint, index):
        output = self.root/'checks'/f'{index:06d}'/'calibration'
        self.save(status='calibrating', calibration_checkpoint=str(checkpoint))
        cmd = self.command('collect', 1, output, checkpoint, '--num-envs', 96, '--steps', 6000)
        self.auxiliary(cmd, output, 'rollout.json')
        fit = output/'swing_fit.json'
        with (output/'fit.log').open('w') as log:
            result = subprocess.run([sys.executable, str(ROOT/'tools/humoslope/calibrate.py'),
                str(output/'rollout.csv'), '--output', str(fit)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not fit.exists(): raise RuntimeError(f'Calibration coverage/fit rejected: {output}')
        return fit

    def run(self):
        first = self.launch_train(1, self.a.checkpoint)
        last_checked = 0
        next_check = self.a.min_stage1
        while True:
            time.sleep(30)
            # A saved RSL checkpoint is only admitted after its write has settled.
            checkpoints = [p for p in first.glob('model_*.pt') if time.time()-p.stat().st_mtime>15]
            latest = max(checkpoints, key=lambda p:int(p.stem.split('_')[-1])) if checkpoints else None
            index = int(latest.stem.split('_')[-1]) if latest else -1
            alive = self.child.poll() is None
            self.save(latest_checkpoint=str(latest) if latest else None, latest_iteration=index)
            if (first/'failure.json').exists(): raise RuntimeError(f'Training failed: {first}/failure.json')
            if not alive and not (first/'completed.json').exists():
                raise RuntimeError(f'Stage I exited without completion: {self.child.returncode}')
            if latest and alive and hasattr(self, 'training_check'):
                self.training_check(latest, index, stage=1)
            if latest and index >= next_check and index > last_checked:
                paused = False
                fit = None
                try:
                    if alive:
                        self.child.send_signal(signal.SIGSTOP); paused = True
                    # Finite full policy and correct checkpoint iteration before
                    # inference; no use of a partially written checkpoint.
                    import torch
                    data = torch.load(latest, map_location='cpu', weights_only=False)
                    if data['iter'] != index or not all(torch.isfinite(v).all() for v in data['model_state_dict'].values()):
                        raise RuntimeError('Invalid checkpoint tensors/iteration')
                    del data
                    report = self.assess(latest, index)
                    self.state['checks'].append(report)
                    self.state['consecutive_passes'] = self.state['consecutive_passes']+1 if report['passed'] else 0
                    if self.state['consecutive_passes'] >= 2:
                        fit = self.calibrate(latest, index)
                except Exception:
                    error = traceback.format_exc()
                    self.state['consecutive_passes'] = 0
                    self.state['checks'].append(dict(iteration=index, passed=False, error=error))
                    print(error, flush=True)
                finally:
                    if paused and self.child.poll() is None: self.child.send_signal(signal.SIGCONT)
                last_checked=index; next_check=index+self.a.eval_interval
                if fit:
                    self.save(status='transitioning', selected_stage1_checkpoint=str(latest),
                              swing_fit=str(fit), transition_reason='Two consecutive complete evaluation passes and admitted calibration')
                    write(self.root/'transition.json', self.state)
                    self.stop_child()
                    second = self.launch_train(2, latest, fit)
                    while self.child.poll() is None:
                        time.sleep(30)
                        files=list(second.glob('model_*.pt'))
                        newest=max(files,key=lambda p:int(p.stem.split('_')[-1])) if files else None
                        self.save(latest_checkpoint=str(newest) if newest else None,
                                  latest_iteration=int(newest.stem.split('_')[-1]) if newest else -1)
                        if (second/'failure.json').exists(): raise RuntimeError('Stage II failure.json present')
                        if hasattr(self,'stage2_check'):
                            self.stage2_check(newest,int(newest.stem.split('_')[-1]) if newest else -1)
                    if not (second/'completed.json').exists() or (second/'failure.json').exists():
                        raise RuntimeError('Stage II exited without successful completion')
                    self.save(status='complete'); return
                self.save(status='training' if alive else 'stage1_limit_without_transition')
            if not alive:
                self.save(status='stage1_limit_without_transition', reason='No forced uncalibrated Stage II transition')
                return


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pace-package',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=100000)
    p.add_argument('--min-stage1',type=int,default=5000)
    p.add_argument('--eval-interval',type=int,default=5000)
    a=p.parse_args()
    if min(a.num_envs,a.iterations,a.min_stage1,a.eval_interval)<1: p.error('Counts must be positive')
    os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
    pipeline=Pipeline(a)
    try: pipeline.run()
    except BaseException:
        pipeline.save(status='failed',error=traceback.format_exc()); raise
    finally: pipeline.stop_child()


if __name__=='__main__': main()
