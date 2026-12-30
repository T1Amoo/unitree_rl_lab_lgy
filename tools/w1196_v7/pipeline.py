"""Run cloud V7 validation and fresh 4096-environment / 100000-iteration training."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/w1196_v7_20261107'
CONTROL = REPORT / 'pipeline'
CONTROL.mkdir(parents=True, exist_ok=False)
stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d_%H-%M-%S')
fit = ROOT / 'reports/w1196_pace_retest_20261106/official_retest_fit'
old = ROOT / 'reports/w1196_v5_20261106/official_fit'
smoke = REPORT / 'training_smoke'
run = ROOT / 'logs/rsl_rl/w1196_v7_pace_dc' / f'{stamp}_v7_colleague_groups_symmetry_off_seed42'
state = dict(status='starting', phase='parameter_admission', supervisor_pid=os.getpid(),
    supervisor_start_ticks=Path('/proc/self/stat').read_text().rsplit(') ', 1)[1].split()[19],
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    fit=str(fit), run=str(run), num_envs=4096, target_iterations=100000, seed=42,
    randomization_profile='colleague', symmetry_mode='off', initialization='random', loaded_checkpoint=None)


def save():
    tmp = CONTROL / 'status.tmp'
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(CONTROL / 'status.json')


sources = []
for relative in ['tools/w1196_v7', 'tools/w1196_v6',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v7',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v6',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5',
    'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v2',
    'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196']:
    sources.extend((ROOT / relative).rglob('*.py'))
sources += [fit / 'pace_parameters.json', fit / 'validation.json', old / 'pace_parameters.json', old / 'validation.json']
hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(CONTROL / 'source_sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
with tarfile.open(CONTROL / 'training_sources.tar.gz', 'x:gz') as tar:
    for relative in sorted(hashes):
        tar.add(ROOT / relative, arcname=relative)


def execute(phase, arguments, log, output):
    for relative, sha in hashes.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == sha, relative
    argv = [sys.executable, *map(str, arguments)]
    state.update(status='running', phase=phase, argv=argv, log=str(log), output=str(output))
    save()
    env = {**os.environ, 'OMNI_KIT_ACCEPT_EULA': 'YES', 'ACCEPT_EULA': 'Y',
           'PYTHONUNBUFFERED': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    with log.open('x') as stream:
        child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT)
        state['pid'] = child.pid
        state['process_start_ticks'] = Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ', 1)[1].split()[19]
        save()
        code = child.wait()
    if code or (output / 'failure.json').exists() or not (output / 'completed.json').exists():
        raise RuntimeError(f'{phase} failed; exit={code}; see {log}')


try:
    sys.path.insert(0, str(ROOT / 'tools/w1196_v6'))
    from validation import verify_inputs
    receipt = json.loads((REPORT / 'v6_stop.json').read_text())
    previous = json.loads((ROOT / 'reports/w1196_v6_delay_bias_20261106/pipeline/status.json').read_text())
    assert receipt['process_gone'] and previous['status'] == 'stopped_by_user'
    for proc in receipt['processes']:
        path = Path('/proc') / str(proc['pid']) / 'stat'
        if path.exists() and receipt['boot_id'] == state['boot_id']:
            fields = path.read_text().rsplit(') ', 1)[1].split()
            assert fields[0] == 'Z' or fields[19] != proc['start_ticks'], 'V6 process still alive'
    state['previous_v6_run'] = previous['run']
    state['previous_stop_receipt'] = str(REPORT / 'v6_stop.json')
    state['parameter_admission'] = verify_inputs(fit / 'pace_parameters.json', fit / 'validation.json',
                                               old / 'pace_parameters.json', old / 'validation.json')
    save()
    base = [ROOT / 'tools/w1196_v7/train.py', '--parameters', fit / 'pace_parameters.json',
            '--validation', fit / 'validation.json', '--baseline-parameters', old / 'pace_parameters.json',
            '--baseline-validation', old / 'validation.json', '--headless', '--device', 'cuda:0']
    execute('v7_training_smoke', base + ['--num_envs', '32', '--max_iterations', '2', '--output', smoke],
            CONTROL / 'smoke.log', smoke)
    alignment = json.loads((smoke / 'alignment_verified.json').read_text())
    assert alignment['runtime_symmetry_object_is_none'] and alignment['independent_delay_groups']
    assert alignment['static_friction_range'] == [.1, 1.3] and alignment['rewards_equal_v2']
    execute('training_v7', base + ['--num_envs', '4096', '--max_iterations', '100000', '--output', run],
            CONTROL / 'train.log', run)
    state.update(status='complete', phase='training_complete')
except BaseException:
    state.update(status='failed', error=traceback.format_exc())
    raise
finally:
    state['ended_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
