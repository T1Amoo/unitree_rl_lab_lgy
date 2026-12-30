"""Run and preserve the approved offline R1 bound/frequency diagnostic."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/w1196_pace'))
from retest_data import digest, write


def review(output):
    result = json.loads((output / 'comparison.json').read_text())
    fields = ['name', 'fold', 'viscous_upper', 'training_rmse_deg', 'withheld_rmse_deg',
              'armature', 'viscous_friction', 'static_dynamic_friction', 'command_delay_steps']
    with (output / 'frequency_cv.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in result['cases']:
            writer.writerow({k: case[k] if k in case else case['parameters'][k] for k in fields})
    lines = ['R1 离线诊断：黏性摩擦上限 3 与 6；仅使用原始第 1–6 组。',
             '第七组轨迹未加载；当前 12 关节参数、机器人和训练未修改。',
             '每个留出频段的模型仅用其余频段选择参数；完整拟合模型单独列出。',
             '误差单位为度，指标为按原始组平衡加权的位置 RMSE。', '']
    for key, bound in result['bound_comparison'].items():
        lines.append(f'黏性摩擦上限 {key}：三折等权综合 RMSE {bound["equal_fold_rmse_deg"]:.6f}°')
        for fold, value in bound['per_fold_deg'].items():
            lines.append(f'  {fold}: {value:.6f}°')
    lines += ['', '逐模型参数和误差：frequency_cv.csv；完整证据：comparison.json。',
              '这些是模型在现有采集条件下的泛化结果，不能直接认定为真实摩擦或机身晃动的因果效应。',
              '需复核各频段和参数触边情况后，再决定是否需要补测；未自动选用任何新执行器参数。']
    (output / 'R1离线诊断.txt').write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, default=ROOT / 'reports/w1196_v8_20261109')
    p.add_argument('--iterations', type=int, default=60)
    p.add_argument('--population', type=int, default=12)
    a = p.parse_args()
    control = a.report / 'r1_cv_pipeline'
    control.mkdir(parents=True, exist_ok=False)
    parameter_path = a.report / 'all12_refit/pace_parameters.json'
    assert digest(parameter_path) == 'd56908090f90bafb7d000066dac96aa3edd772c8bab0d9e52eca92a1b333591a'
    sources = [ROOT / 'tools/w1196_v8' / x for x in
               ['r1_cv_design.py', 'diagnose_r1_cv.py', 'r1_cv_pipeline.py']]
    sources += [ROOT / 'tools/w1196_pace' / x for x in
                ['coverage_refresh_data.py', 'fit_batch_data.py', 'protocol.py',
                 'replay_support.py', 'retest_data.py', 'dataset.py',
                 'coverage_campaign.py', 'subset_fit_data.py']]
    sources += [parameter_path,
                ROOT / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v5/body_env_cfg.py',
                ROOT / 'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196_cfg.py',
                ROOT / 'data/w1196_pace/coverage_refresh_dataset_20261109/manifest.json']
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in sources}
    write(control / 'source_sha256.json', hashes)
    for path in sources:
        dest = control / 'source_snapshot' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    state = dict(status='preparing', phase='selfcheck', started_epoch=time.time(),
                 supervisor_pid=os.getpid(),
                 supervisor_start_ticks=Path('/proc/self/stat').read_text().rsplit(') ', 1)[1].split()[19],
                 boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                 cases=8, iterations=a.iterations, population=a.population,
                 group7_opened=False, group7_used_for_selection=False,
                 original_parameters_sha256=digest(parameter_path),
                 hardware_or_training_modified=False, cloud_baseline_stop_issued=False)

    def save():
        state['updated_epoch'] = time.time()
        write(control / 'status.json', state)

    save()
    try:
        environ = {**os.environ, 'OMNI_KIT_ACCEPT_EULA': 'YES', 'ACCEPT_EULA': 'Y',
                   'PYTHONUNBUFFERED': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
        for phase, population in [('selfcheck', 2), ('fitting', a.population)]:
            assert all(digest(ROOT / path) == sha for path, sha in hashes.items())
            output = a.report / ('r1_cv_selfcheck' if phase == 'selfcheck' else 'r1_cv')
            argv = [sys.executable, '-u', str(ROOT / 'tools/w1196_v8/diagnose_r1_cv.py'),
                    '--output', str(output), '--population', str(population),
                    '--iterations', str(a.iterations), '--headless', '--device', 'cuda:0']
            if phase == 'selfcheck':
                argv.append('--self-check')
            log = control / (phase + '.log')
            state.update(status='running', phase=phase, argv=argv, output=str(output),
                         log=str(log), num_envs=8 * 14 * population)
            state.pop('progress', None)
            state.pop('replay', None)
            with log.open('x') as stream:
                child = subprocess.Popen(argv, cwd=ROOT, env=environ, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT)
                state.update(pid=child.pid,
                             process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ', 1)[1].split()[19])
                save()
                while child.poll() is None:
                    for name, key in [('progress.json', 'progress'), ('replay_state.json', 'replay')]:
                        if (output / name).exists():
                            state[key] = json.loads((output / name).read_text())
                    progress = state.get('progress')
                    if progress and progress['iteration'] >= 2:
                        history = json.loads((output / 'history.json').read_text())
                        per_iteration = (history[-1]['elapsed_s'] - history[0]['elapsed_s']) / (len(history) - 1)
                        state['estimated_seconds_remaining'] = per_iteration * (a.iterations - progress['iteration'] + 1)
                    save()
                    time.sleep(5)
            if child.returncode or (output / 'failure.json').exists() or not (output / 'completed.json').exists():
                raise RuntimeError(f'{phase} failed, exit={child.returncode}; see {log}')
            completed = json.loads((output / 'completed.json').read_text())
            assert completed['group7_opened'] is False
            if phase == 'selfcheck':
                assert completed['passed']
            else:
                assert completed['completed'] and completed['original_parameters_unchanged']
            state[phase + '_result'] = completed
            save()
        assert all(digest(ROOT / path) == sha for path, sha in hashes.items())
        review(a.report / 'r1_cv')
        state.update(status='complete_review_required', phase='cross_validation_complete',
                     finished_epoch=time.time(), estimated_seconds_remaining=0)
        save()
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    main()
