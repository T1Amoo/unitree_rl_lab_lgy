"""Compare checkpoint pairs and their continuations against the historical 76600 policy."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from evaluate_quiet_walk import evaluate, grade
from evaluate_stand_pose import export, write_result
from cruise_screen import long_cruise, screen
from transition_eval import evaluate_transitions, failures
from screen_gait_76600 import COMMANDS, REFERENCE_SHA, grade as gait_grade

ROOT = Path(__file__).resolve().parents[2]
WALK_SHA = 'aa11970fd9021cfa61475ddcbb52eb48b1bc55ec6103e7c68dcae6fb9ca16325'
START = 76600
ARMS = ('control', 'balanced')


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refs_from(directory, stand_package):
    refs = [load(directory / 'comparisons' / f'reference_{n}.json') for n in (75000, START)]
    if [r['checkpoint_sha256'] for r in refs] != [WALK_SHA, REFERENCE_SHA]:
        raise ValueError('Historical walking/standing reference hashes differ from the original baselines')
    if load(stand_package / 'manifest.json')['checkpoint_sha256'] != REFERENCE_SHA:
        raise ValueError('Incorrect standing policy for speed-matched braking')
    for ref in refs:
        if set(ref['tests']) != set(COMMANDS) or len(ref['transitions']) != 36 or len(ref['cruise_30s']['trials']) != 3:
            raise ValueError('Historical reference does not contain all matched trial sets')
    return refs


def evaluate_package(package, stand_package, refs):
    result = evaluate(package)
    result['transitions'] = evaluate_transitions(package, six_directions=True)
    result['cruise_30s'] = long_cruise(package)
    result['checkpoint_sha256'] = load(package / 'manifest.json')['checkpoint_sha256']
    result['cruise_screen'] = screen(package, stand_package, result, *refs)
    base = grade(result, *refs)
    base['failed_items'].extend(failures(result['transitions'], *(r['transitions'] for r in refs)))
    base['failed_items'].extend(result['cruise_screen']['failures'])
    base['passed'] = not base['failed_items']
    result['selection'] = base
    failed, incomplete, symmetry, floor = gait_grade(result, refs[1])
    keep = not incomplete and not any(v for k,v in failed.items() if k not in ('步态改善', '原筛选'))
    result['gait_76600'] = dict(preserved_76600=keep, pass_candidate=not incomplete and not any(failed.values()),
                                failed=failed, incomplete=incomplete, mirror_knee_rom_error_deg=symmetry,
                                min_directional_swing_height_cm=floor)
    return result


def metrics(result):
    out = {}
    names = result['joints']
    for command, (axis, target) in COMMANDS.items():
        r = result['tests'][command]
        prefix = command + '/'
        out[prefix+'fell'] = int(r['fell'])
        if r['fell']:
            continue
        out[prefix+'speed'] = r['velocity'][axis]
        out[prefix+'abs_speed_error'] = abs(r['velocity'][axis]-target)
        for i, leg in enumerate('LR'):
            out[prefix+f'{leg}4_rom_deg'] = r['rom_deg'][names.index(f'joint_{leg}4')]
            out[prefix+f'{leg}4_support_deg'] = r['stance_knee_mean_deg_LR'][i]
            out[prefix+f'{leg}_lift_cm'] = r['swing_height_cm'][i]
        for metric in ('width_cm','edge_p10_cm','stand_pose_deg','stand_path_m','stand_joint_rms_rad_s','stand_both'):
            out[prefix+metric] = r[metric]
    turns = result['transitions'].values()
    out['stop/falls_of_36'] = sum(t['fell'] for t in turns)
    out['stop/above_5deg_surviving'] = sum(not t['fell'] and t['brake_max_tilt_deg']>5. for t in turns)
    cruises = result['cruise_30s']['trials']
    out['long/falls_of_3'] = sum(t['fell'] for t in cruises)
    if not out['long/falls_of_3']:
        out['long/worst_abs_lateral_m'] = max(t['max_abs_lateral_m'] for t in cruises)
        out['long/worst_abs_yaw_deg'] = max(t['max_abs_yaw_deg'] for t in cruises)
    return out


def differences(current, reference):
    return {k: current[k]-reference[k] for k in current.keys() & reference.keys()
            if current[k] is not None and reference[k] is not None}


def assemble(experiment, reference, target, history=None):
    # Either evaluator may publish first if the next arm starts before the last CPU replay finishes.
    with (experiment/'pairing.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        baseline = metrics(reference)
        rows = {}
        if history is not None:
            previous = load(history/'paired_summary.json')
            if previous['parent_sha256'] != REFERENCE_SHA or previous['reference'] != baseline:
                raise ValueError(f'Historical paired report has a different 76600 reference: {history}')
            rows = {int(n): group for n, group in previous['matched_by_global_iteration'].items()}
        summary = experiment/'paired_summary.json'
        if summary.is_file():
            target = max(target, load(summary)['target_iteration'])
        target = max(target, max(rows, default=START))
        for n in range(START+100, target+1, 100):
            group = rows.get(n, {})
            for arm in ARMS:
                p = experiment/arm/'comparisons'/f'model_{n}.json'
                if not p.is_file():
                    continue
                r = load(p)
                origin = r.get('reference_76600_sha256', r['parent_sha256'])
                if r['arm'] != arm or r['iteration'] != n or origin != REFERENCE_SHA:
                    raise ValueError(f'Incorrect arm identity in {p}')
                if arm in group and group[arm]['sha256'] != r['checkpoint_sha256']:
                    raise ValueError(f'Historical comparison and {p} have different checkpoint weights')
                m = metrics(r)
                g = r['gait_76600']
                group[arm] = dict(sha256=r['checkpoint_sha256'], metrics=m,
                                  delta_from_76600=differences(m, baseline), preserved_76600=g['preserved_76600'],
                                  candidate=g['pass_candidate'], failures={k:len(v) for k,v in g['failed'].items()},
                                  incomplete=g['incomplete'])
            if all(arm in group for arm in ARMS):
                group['balanced_minus_control'] = differences(group['balanced']['metrics'], group['control']['metrics'])
            if group:
                rows[n] = group
        rows = dict(sorted(rows.items()))
        candidates = [dict(arm=arm, iteration=n, sha256=group[arm]['sha256']) for n, group in rows.items()
                      for arm in ARMS if arm in group and group[arm]['candidate']]
        write_result(summary, dict(parent_sha256=REFERENCE_SHA, reference=baseline,
                     target_iteration=target, admitted=candidates, matched_by_global_iteration=rows))
        document = ['# V8 76600 同起点续训对照', '',
                    '同一行的 A 为原配置续训，B 为均衡长命令采样。速度依次为前进 +0.5、后退 −0.3、左移 +0.3、右移 −0.3 的实速，单位 m/s。完整表另含转向、逐腿运动范围、净足距、停后活动及分方向差值。', '',
                    '| 续训轮数 | 策略 | 前进 | 后退 | 左移 | 右移 | 后退膝幅 L/R ° | 后退抬脚 L/R cm | 通过步态保留 | 入选 |',
                    '|---:|---|---:|---:|---:|---:|---:|---:|---|---|']
        def table_line(offset, label, m, keep, admitted):
            fmt = lambda key: '—' if m.get(key) is None else f'{m[key]:.3f}'
            pair = lambda keys: ' / '.join(fmt(k) for k in keys)
            return (f'| {offset} | {label} | ' + ' | '.join(fmt(k+'/speed') for k in ('forward_05','reverse','left','right'))
                    + ' | ' + pair(['reverse/L4_rom_deg','reverse/R4_rom_deg']) + ' | '
                    + pair(['reverse/L_lift_cm','reverse/R_lift_cm']) + f' | {keep} | {admitted} |')
        document.append(table_line(0,'历史 76600',baseline,'参照','参照'))
        for n,group in rows.items():
            for arm,label in (('control','A'),('balanced','B')):
                if arm in group:
                    g=group[arm]
                    document.append(table_line(n-START, f'{label} {n}',g['metrics'],
                                              '是' if g['preserved_76600'] else '否','是' if g['candidate'] else '否'))
        document += ['', '单个种子、同一名义 MuJoCo 环境。A 对历史起点反映这一轮继续 PPO 更新及重启采样的联合影响；相同续训轮次 B 减 A 反映调整采样的观测差异，也含两条随机学习轨迹的分化。']
        md = experiment/'paired_summary.md'
        temp = md.with_suffix('.tmp')
        temp.write_text('\n'.join(document)+'\n')
        os.replace(temp, md)


def verify_lineage(run, arm, start):
    parent = load(run/'continuation_provenance.json')
    nearest = parent
    while True:
        if (parent['source_iteration'] != start or parent.get('reference_76600_sampling_trial') != arm
                or not parent['actor_critic_and_noise_restored_exactly'] or not parent['adam_state_restored_exactly']):
            raise ValueError(f'{run} did not restore the expected {arm} policy and Adam state at {start}')
        if start == START:
            if parent['source_checkpoint_sha256'] != REFERENCE_SHA:
                raise ValueError(f'{run} started from different 76600 weights')
            return nearest
        checkpoint = Path(parent['source_checkpoint'])
        if checkpoint.name != f'model_{start}.pt' or sha(checkpoint) != parent['source_checkpoint_sha256']:
            raise ValueError(f'Incorrect continuation checkpoint: {checkpoint}')
        run = checkpoint.parent
        parent = load(run/'continuation_provenance.json')
        if not START <= parent['source_iteration'] < start:
            raise ValueError(f'Non-decreasing continuation ancestry at {run}')
        start = parent['source_iteration']


def watcher(args):
    run = args.run.resolve()
    experiment = args.experiment.resolve()
    out = experiment/args.arm/'comparisons'
    out.mkdir(exist_ok=True, parents=True)
    refs = refs_from(args.reference_report, args.standing_package)
    assemble(experiment, refs[1], args.target, args.history)
    points = list(range(args.start + args.interval, args.target, args.interval)) + [args.target]
    parent = None
    for n in points:
        ckpt = run/f'model_{n}.pt'
        dest = out/f'model_{n}.json'
        while not ckpt.is_file():
            if args.ready_only:
                return
            if (run/'completed.json').exists() or (run/'failure.json').exists():
                raise RuntimeError(f'Trainer finished without {ckpt.name}')
            time.sleep(8)
        if parent is None:
            parent = verify_lineage(run, args.arm, args.start)
        if dest.exists():
            r = load(dest)
            if r['checkpoint_sha256'] != sha(ckpt) or r['run'] != str(run):
                raise ValueError(f'Stored comparison belongs to another run or checkpoint: {dest}')
            continue
        for attempt in range(5):
            try:
                with tempfile.TemporaryDirectory() as td, open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
                    pkg = Path(td)/'pkg'
                    export(ckpt, pkg)
                    if load(pkg/'manifest.json')['iteration'] != n:
                        raise ValueError(f'{ckpt} payload iteration mismatch')
                    result = evaluate_package(pkg, args.standing_package, refs)
                break
            except (EOFError, OSError, RuntimeError):
                if attempt==4:
                    raise
                time.sleep(3)
        result.update(arm=args.arm, iteration=n, updates_from_76600=n-START, reference_76600_sha256=REFERENCE_SHA,
                      source_iteration=args.start, parent_sha256=parent['source_checkpoint_sha256'], run=str(run))
        write_result(dest, result)
        assemble(experiment, refs[1], args.target, args.history)
        print(args.arm,n,'preserved',result['gait_76600']['preserved_76600'],'candidate',result['gait_76600']['pass_candidate'],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--reference-report',type=Path,required=True)
    p.add_argument('--standing-package',type=Path,help='Override the retained historical 76600 replay package')
    p.add_argument('--start',type=int,default=START,help='Global iteration restored by this training segment')
    p.add_argument('--interval',type=int,default=100,help='Updates between evaluations; the target is always included')
    p.add_argument('--history',type=Path,help='Read previous paired results into the new summary')
    p.add_argument('--target',type=int,default=77100)
    p.add_argument('--ready-only',action='store_true',help='Return at the first as-yet unwritten checkpoint')
    args=p.parse_args()
    if args.start < START or args.target <= args.start or args.start % 100 or args.target % 100:
        p.error('--start and --target must be increasing saved global checkpoints at or after 76600')
    if args.interval <= 0 or args.interval % 100:
        p.error('--interval must be a positive multiple of the 100-update save interval')
    if args.history is not None and args.history.resolve() == args.experiment.resolve():
        p.error('--history and the writable --experiment must be different directories')
    if args.standing_package is None:
        candidates = [ROOT/'reports/w1196_v8_stand_push_20261123/baseline_76600',
                      ROOT/'deploy/policies/w1196_v8_flat_stand_pose_76600']
        args.standing_package = next((p for p in candidates if (p/'manifest.json').is_file()
                                     and load(p/'manifest.json').get('checkpoint_sha256') == REFERENCE_SHA), None)
        if args.standing_package is None:
            p.error('No verified 76600 package found; specify --standing-package')
    torch.set_num_threads(1)
    watcher(args)
