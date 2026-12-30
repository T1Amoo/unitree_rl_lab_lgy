"""Build the new hardware-epoch dataset, self-check, then run durable PACE fitting."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from coverage_refresh_data import build
from retest_data import digest, write

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--raw-root', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    control = a.report / 'pipeline'
    control.mkdir(exist_ok=False)
    sources = [ROOT/'tools/w1196_pace'/name for name in (
        'coverage_refresh_data.py', 'run_coverage_refresh.py', 'fit_official_subset.py',
        'subset_fit_data.py', 'retest_data.py', 'dataset.py', 'replay_support.py',
        'fit_batch_data.py', 'protocol.py', 'highspeed.py', 'coverage_campaign.py')]
    sources.append(ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5/body_env_cfg.py')
    snapshot = control/'source_snapshot'
    snapshot.mkdir()
    hashes = {str(x): digest(x) for x in sources}
    for x in sources:
        shutil.copy2(x, snapshot/x.name)
    write(control/'source_sha256.json', hashes)
    state = dict(status='building_dataset', supervisor_pid=os.getpid(),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        started_epoch=time.time(), inventory_sha256=digest(a.inventory),
        previous=str(a.previous), previous_sha256=digest(a.previous),
        dataset=str(a.dataset), output=str(a.report/'official_fit'),
        fit_fields=['armature', 'viscous_friction', 'static_dynamic_friction', 'command_delay_steps'],
        torque_speed_curve='unchanged official DC: large cap=stall=26Nm speed=6rad/s; small cap=stall=5.8Nm speed=29rad/s',
        dyno_ratio_estimate_used_as_measured_envelope=False,
        hardware_or_training_modified=False, holdout_used_for_parameter_selection=False)
    def save():
        state['updated_epoch'] = time.time()
        write(control/'status.json', state)
    save()
    try:
        build(a.inventory, a.raw_root, a.dataset)
        m = json.loads((a.dataset/'manifest.json').read_text())
        state.update(manifest_sha256=digest(a.dataset/'manifest.json'), joint_order=m['joint_order'],
            unchanged_joints=m['unchanged_joints'], fit_records=14*len(m['joint_order']),
            validation_records=3*len(m['joint_order']))
        env = {**os.environ, 'OMNI_KIT_ACCEPT_EULA':'YES', 'ACCEPT_EULA':'Y',
               'PYTHONUNBUFFERED':'1', 'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        for stage, population in [('selfcheck', 2), ('fitting', 12)]:
            output = a.report/('selfcheck' if stage == 'selfcheck' else 'official_fit')
            argv = [sys.executable, '-u', str(ROOT/'tools/w1196_pace/fit_official_subset.py'),
                '--manifest', str(a.dataset/'manifest.json'), '--previous', str(a.previous),
                '--output', str(output), '--population', str(population), '--iterations', '60',
                '--headless', '--device', 'cuda:0']
            if stage == 'selfcheck':
                argv.append('--self-check')
            state.update(status=stage, argv=argv, log=str(control/(stage+'.log')),
                         population=population, num_envs=population*state['fit_records'])
            with (control/(stage+'.log')).open('x') as log:
                child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
                state.update(pid=child.pid, process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
                save()
                while child.poll() is None:
                    for name, key in [('progress.json','progress'), ('replay_state.json','replay')]:
                        if (output/name).exists():
                            state[key] = json.loads((output/name).read_text())
                    save()
                    time.sleep(5)
            if child.returncode or (output/'failure.json').exists() or not (output/'completed.json').exists():
                raise RuntimeError(f'{stage} failed: exit={child.returncode}; see {control/(stage+".log")}')
            result = json.loads((output/'completed.json').read_text())
            if stage == 'selfcheck' and not result['passed']:
                raise RuntimeError('Replay self-check failed')
            state[stage+'_result'] = result
        if any(digest(path) != sha for path, sha in hashes.items()):
            raise RuntimeError('Source changed during fitting')
        state.update(status='complete_review_required', finished_epoch=time.time())
        save()
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    main()
