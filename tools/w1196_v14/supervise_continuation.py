"""Evaluate V14 continuation checkpoints alongside a separately managed trainer."""
import argparse
import collections
import fcntl
import hashlib
import json
import os
from math import hypot
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_HASHES = {
    'model_42000.pt': 'b69bb6a2b860f4a36f2144c7ac42b145de6119aa7a70ea54ba186d2b651176bc',
    'model_52500.pt': '7d46ca5c1bb8aef9cb7b9862b71b9b7632c144b6630b16622994755d68f3598f',
    'model_51000.pt': '249ef832fdd3e670de1aa54051f510b2c1fc87005908be54d074c651fa142acd',
    'model_44500.pt': 'f673db46c7ea959a793ea6398a418735eb7a63760e503d630fb1079bc4d44d93',
}
EVALUATOR = Path(__file__).with_name('evaluate_continuation.py')
LIMITS = dict(nominal_forward_loss_mps=.02, nominal_lateral_gain_cm_m=3.,
              nominal_abs_yaw_gain_deg=3., nominal_tilt_gain_deg=.75,
              nominal_knee_loss_deg=4., nominal_lift_loss_cm=.6,
              other_axis_error_gain_mps=.05, turn_error_gain_rad_s=.12,
              stress_lateral_allowed_rise_cm_m=2., stress_lateral_improvement_cm_m=2.,
              stress_lateral_improvement_fraction=.10)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(pid):
    stat = Path(f'/proc/{pid}/stat')
    try:
        fields = stat.read_text().rsplit(') ', 1)[1].split()
        if fields[0] != 'Z':
            return dict(pid=pid, boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                        start_ticks=fields[19])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return {}


def require_identity(report, checkpoint):
    if report['iteration'] != int(checkpoint.stem.split('_')[1]) or report['checkpoint_sha256'] != digest(checkpoint):
        raise ValueError(f'Evaluation checkpoint identity differs: {checkpoint}')
    if len(report['summary']) != 4 or not report.get('unilateral_holdout') or not report.get('trials'):
        raise ValueError('Incomplete evaluation matrix')
    return report


def get_eval(folder, checkpoint):
    folder.mkdir(parents=True,exist_ok=True)
    dest = folder/(checkpoint.stem+'.json')
    with dest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            argv=[sys.executable,'-u',str(EVALUATOR),'--checkpoint',str(checkpoint),'--output',str(dest)]
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            with dest.with_suffix('.log').open('a') as log:
                subprocess.run(['nice','-n','12',*argv],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return require_identity(read(dest),checkpoint)


def get_lateral_clearance(folder, checkpoint, speed=.3, condition='nominal', physics_samples=False, matched_j6=False):
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / (checkpoint.stem + '.json')
    if not dst.exists():
        tmp = dst.with_suffix('.partial.json')
        script = Path(__file__).with_name('evaluate_foot_clearance.py')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
               'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        with dst.with_suffix('.log').open('a') as log:
            subprocess.run(['nice', '-n', '12', sys.executable, '-u', str(script),
                            '--checkpoint', str(checkpoint), '--condition', condition, '--speed', str(speed),
                            *(['--physics-samples'] if physics_samples else []), *(['--matched-j6'] if matched_j6 else []),
                            '--output', str(tmp)], cwd=ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        tmp.replace(dst)
    report = read(dst)
    if (report['sha'] != digest(checkpoint) or set(report['results']) != {'left', 'right'}
            or report['speed'] != speed or report['condition'] != condition or report.get('matched_j6', False) != matched_j6
            or (physics_samples and report['dt_s'] != report.get('physics_dt_s'))):
        raise ValueError(f'Invalid sidestep evaluation for {checkpoint}')
    return report


def compare_lateral_clearance(previous, current):
    sides = {}
    for name, sign in [('left', 1), ('right', -1)]:
        values = []
        for report in (previous, current):
            row = report['results'][name]
            trials = row['trials']
            speeds = [t['mean_vy'] for t in trials if t['mean_vy'] is not None]
            gap = row['metrics'].get('conservative_rect_gap')
            values.append(dict(
                below_2cm_fraction=gap['below']['0.02'] if gap else None,
                foot_contact_frames=row['sole_contact_frames'], falls=sum(t['fell'] for t in trials),
                speed_mps=sign * statistics.mean(speeds) if speeds else None,
                seeds_and_phases=[(t['seed'], t['prelude']) for t in trials]))
        ref, result = values
        if ref.pop('seeds_and_phases') != result.pop('seeds_and_phases'):
            raise ValueError('Sidestep trial seeds or phases differ')
        sides[name] = dict(reference=ref, candidate=result)
        for field, delta, scale in [('below_2cm_fraction', 'below_2cm_change_pp', 100),
                                    ('speed_mps', 'speed_change_mps', 1)]:
            a, b = ref[field], result[field]
            sides[name][delta] = None if a is None or b is None else scale * (b - a)
    return sides


def strict_clearance_geometry(trials, geometry, aggregate):
    """Count strict inequalities at full simulation precision, including boundary equality."""
    counts = [t['strict_gaps'][geometry] for t in trials if t['frames']]
    total = sum(t['frames'] for t in trials)
    n_low = sum(c['n_at_or_below_2cm'] for c in counts)
    n_high = sum(c['n_above_3cm'] for c in counts)
    per_trial = [(t['strict_gaps'][geometry]['n_above_3cm'] / t['frames'], t['seed'])
                 for t in trials if t['frames']]
    worst = min(per_trial) if per_trial else (None, None)
    result = dict(min_m=aggregate['min'], frames=total, n_at_or_below_2cm=n_low, n_above_3cm=n_high,
                  fraction_strictly_above_3cm=n_high / total if total else None,
                  worst_trial_fraction_strictly_above_3cm=worst[0], worst_seed=worst[1])
    # Integer comparison also handles exactly 95 percent.
    return result, bool(total and aggregate['min'] > .02 and not n_low and 100*n_high >= 95*total)


def clearance_gate(reference, candidate, strict_gap3=False, gap_diagnostics=False):
    """Use both foot geometries and a matched tracking check at the in-range lateral command."""
    strict_gap3 = strict_gap3 or gap_diagnostics
    failures = []
    details = {}
    command = reference['nominal']['speed']
    for condition in ('nominal', 'train'):
        base, current = reference[condition], candidate[condition]
        for key in ('condition', 'speed', 'plant_sha256', 'duration_s', 'dt_s'):
            if base[key] != current[key]:
                raise ValueError(f'Lateral clearance protocol differs: {key}')
        if strict_gap3 and (command != .25 or current['condition'] != condition or current['speed'] != .25
                            or current['dt_s'] != .005 or current['policy_dt_s'] != .02 or current['duration_s'] != 8.):
            raise ValueError('Unexpected ±0.25 m/s physics-rate clearance protocol')
        for side, sign in (('left', 1), ('right', -1)):
            baseline, tested = (report['results'][side] for report in (base, current))
            label = f'{condition}/{side}'
            a, b = baseline['trials'], tested['trials']
            pairing = ['seed', 'prelude', 'extra_delay_steps', 'encoder_bias_rad']
            if len(a) != 6 or len(b) != 6 or any(
                ref[key] != cur[key] for ref, cur in zip(a,b) for key in pairing
            ):
                raise ValueError(f'Unpaired lateral clearance trials: {label}')
            full_trial_frames = round(current['duration_s'] / current['dt_s'])
            falls = sum(t['fell'] for t in b)
            row = details[label] = dict(falls=falls, sole_contact_frames=tested['sole_contact_frames'],
                                        frames=tested['total_frames'])
            if falls or any(t['frames'] != full_trial_frames for t in b):
                failures.append(f'{label}: incomplete trial or fall')
            if tested['sole_contact_frames']:
                failures.append(f'{label}: sole contact')
            if strict_gap3:
                expected_ticks = round(current['duration_s'] / current['policy_dt_s'])
                if any(t['frames'] == full_trial_frames and not t.get('effective_command_all_ticks') for t in a):
                    raise ValueError(f'Reference has incomplete effective command evidence: {label}')
                if any(not t.get('effective_command_all_ticks') or t.get('actual_policy_ticks') != expected_ticks for t in b):
                    failures.append(f'{label}: effective 0.25 m/s command not confirmed for every policy tick')
            if any(t['mean_vy'] is None for t in (b if strict_gap3 else a+b)):
                failures.append(f'{label}: missing lateral velocity')
                continue
            baseline_speeds = [sign*t['mean_vy'] for t in a if t['mean_vy'] is not None]
            reference_speed = statistics.mean(baseline_speeds) if baseline_speeds else None
            speed = sign * statistics.mean(t['mean_vy'] for t in b)
            minimum = .8 * command
            if strict_gap3:
                slowest = min(b, key=lambda trial: sign * trial['mean_vy'])
                slowest_speed = sign * slowest['mean_vy']
                row.update(slowest_trial_speed_mps=slowest_speed, slowest_trial_seed=slowest['seed'])
                if slowest_speed < minimum:
                    failures.append(f'{label}: slowest trial {slowest_speed:.3f} below {minimum:.3f} m/s')
                if reference_speed is not None:
                    max_error = abs(reference_speed - command) + LIMITS['other_axis_error_gain_mps']
                    row['max_axis_error_mps'] = max_error
                    if abs(speed - command) > max_error + 1.e-9:
                        failures.append(f'{label}: speed tracking error exceeds {max_error:.3f} m/s')
            elif reference_speed is not None:
                minimum = max(minimum, reference_speed - LIMITS['other_axis_error_gain_mps'])
            row.update(reference_actual_speed_mps=reference_speed, actual_speed_mps=speed,
                       minimum_speed_mps=minimum)
            if not strict_gap3 and speed < minimum:
                failures.append(f'{label}: actual speed {speed:.3f} below {minimum:.3f} m/s')
            for geometry in ('conservative_rect_gap', 'geom_3d_gap'):
                gap = tested['metrics'].get(geometry)
                if not gap:
                    failures.append(f'{label}: missing {geometry}')
                    continue
                if strict_gap3:
                    row[geometry], passed = strict_clearance_geometry(b, geometry, gap)
                    if not passed and not gap_diagnostics:
                        failures.append(f"{label}/{geometry}: min {100*gap['min']:.2f} cm, "
                                        f"{row[geometry]['n_above_3cm']}/{row[geometry]['frames']} frames > 3 cm")
                    continue
                row[geometry] = dict(min_m=gap['min'], below_2cm_fraction=gap['below']['0.02'],
                                     below_4cm_fraction=gap['below']['0.04'])
                if gap['min'] < .02 or gap['below']['0.04'] > .05 + 1e-12:
                    failures.append(f'{label}/{geometry}: min {100*gap["min"]:.2f} cm, '
                                    f'{100*gap["below"]["0.04"]:.2f}% of frames below 4 cm')
    if gap_diagnostics:
        return dict(eligible=not failures, reasons=failures, command_mps=command, directions=details,
                    gap_measurements_only=True)
    if strict_gap3:
        return dict(eligible=not failures, reasons=failures, command_mps=command, directions=details,
                    exclusive_min_gap_m=.02, min_fraction_strictly_above_3cm=.95)
    return dict(eligible=not failures, reasons=failures, command_mps=command,
                min_gap_m=.02, min_fraction_at_or_above_4cm=.95, directions=details)


def compare(base, candidate, separate_lateral=False, require_drift_gain=True):
    def index(report):
        return {(t['condition'],t['scenario'],t['seed']): t for t in report['trials']}
    old,new=index(base),index(candidate)
    if (old.keys()!=new.keys() or base['plant_sha256']!=candidate['plant_sha256']
            or base['protocol']!=candidate['protocol']):
        raise ValueError('Evaluation scenarios, plant or protocol differ')
    fails=[]; metrics={}; groups=collections.defaultdict(list)
    for key in sorted(old):
        a,b=old[key],new[key]
        if any(a[k]!=b[k] for k in ('extra_delay_steps','encoder_bias_rad','command','prelude_s')):
            raise ValueError(f'Unpaired conditions: {key}')
        # When the training range is reduced, the legacy ±0.3 m/s lateral trials
        # stay in the raw evaluation. The matched in-range clearance gate grades them separately.
        if separate_lateral and key[1] in ('left', 'right'):
            continue
        if b['fell'] and not a['fell']:
            fails.append(f'new fall: {key}')
        if not a['fell'] and not b['fell']:
            groups[key[:2]].append((a,b))
    stress=collections.defaultdict(list)
    for (condition,scenario), pairs in groups.items():
        def diff(k, j=None):
            if j is None:return statistics.mean(b[k]-a[k] for a,b in pairs)
            return statistics.mean(b[k][j]-a[k][j] for a,b in pairs)
        metrics[f'{condition}/{scenario}']={'paired_survivors': len(pairs)}
        def limit(k,delta,maximum):
            metrics[f'{condition}/{scenario}'][k]=delta
            if delta>maximum+1e-9:
                fails.append(f'{condition}/{scenario} {k} delta {delta:.5g} exceeds {maximum:.5g}')
        fwd='_to_fwd' in scenario
        if fwd and any(a['abs_lateral_cm_per_m'] is None or b['abs_lateral_cm_per_m'] is None for a,b in pairs):
            fails.append(f'{condition}/{scenario}: no positive forward displacement')
            continue
        if fwd:
            metrics[f'{condition}/{scenario}'].update(
                delta_forward_mps=diff('forward_speed_mps'),delta_lateral_cm_m=diff('abs_lateral_cm_per_m'),
                delta_signed_yaw_deg=diff('terminal_yaw_deg'),delta_abs_yaw_deg=diff('abs_terminal_yaw_deg'))
        if condition=='nominal':
            if fwd:
                limit('forward_speed_loss',-diff('forward_speed_mps'),LIMITS['nominal_forward_loss_mps'])
                limit('lateral_rise',diff('abs_lateral_cm_per_m'),LIMITS['nominal_lateral_gain_cm_m'])
                limit('yaw_rise',diff('abs_terminal_yaw_deg'),LIMITS['nominal_abs_yaw_gain_deg'])
            elif scenario!='march':
                cap=LIMITS['turn_error_gain_rad_s'] if scenario.startswith('turn_') else LIMITS['other_axis_error_gain_mps']
                limit('axis_tracking_error',diff('cmd_axis_error'),cap)
            else:
                limit('march_horizontal_speed_rise',statistics.mean(
                    hypot(b['mean_body_vx_mps'],b['mean_body_vy_mps'])-
                    hypot(a['mean_body_vx_mps'],a['mean_body_vy_mps']) for a,b in pairs),
                    LIMITS['other_axis_error_gain_mps'])
            limit('tilt_rise',diff('tilt_rms_deg'),LIMITS['nominal_tilt_gain_deg'])
            for j,side in enumerate('LR'):
                limit('knee_loss_'+side,-diff('knee_rom_lr_deg',j),LIMITS['nominal_knee_loss_deg'])
                limit('lift_loss_'+side,-diff('clearance_lr_cm',j),LIMITS['nominal_lift_loss_cm'])
        if condition in ('delay','combined') and fwd:
            stress[condition].append((statistics.mean(a['abs_lateral_cm_per_m'] for a,b in pairs),
                                      statistics.mean(b['abs_lateral_cm_per_m'] for a,b in pairs)))
    improvements={}
    material=[]
    for condition in ('delay','combined'):
        vals=stress[condition]
        if len(vals)!=6:
            fails.append(f'{condition}: missing one or more forward scenarios');continue
        a,b=[statistics.mean(z) for z in zip(*vals)]
        improvement=a-b
        improvements[condition]=dict(reference=a,candidate=b,improvement_cm_per_m=improvement)
        if -improvement>LIMITS['stress_lateral_allowed_rise_cm_m']:
            fails.append(f'{condition}: aggregate lateral drift grew {-improvement:.2f} cm/m')
        material.append(improvement>=max(LIMITS['stress_lateral_improvement_cm_m'],a*LIMITS['stress_lateral_improvement_fraction']))
    if require_drift_gain and not any(material):
        fails.append('Neither delay nor combined reduced lateral drift materially')
    score=statistics.mean(v['improvement_cm_per_m'] for v in improvements.values()) if improvements else None
    return dict(eligible=not fails, reasons=fails, score=score, stress=improvements,
                material_forward_drift_improvement=any(material), paired_metrics=metrics,
                iteration=candidate['iteration'], reference_iteration=base['iteration'],
                reference_sha256=base['checkpoint_sha256'],
                checkpoint_sha256=candidate['checkpoint_sha256'], thresholds=LIMITS)


def transition_diagnostics(result):
    """Retain measured gap distributions, grading only execution, contact and falls."""
    failures = []
    for condition, stages in result['results'].items():
        trials = result['trials'][condition]
        for trial in trials:
            if trial['prelude_fall']:
                failures.append(f"{condition}: prelude fall for seed {trial['seed']}")
        for name, stage in stages.items():
            if stage['trials'] != len(result['seeds']) or stage['frames'] != stage['expected_frames']:
                failures.append(f'{condition}/{name}: incomplete phase')
            if stage['contacts'] or stage['falls']:
                failures.append(f'{condition}/{name}: foot contact or fall')
            if any(not t['segments'][name]['effective_command_matched'] for t in trials if name in t['segments']):
                failures.append(f'{condition}/{name}: effective command mismatch')
    return dict(eligible=not failures, reasons=failures, directions=result['results'], gap_measurements_only=True)


def get_lateral_transitions(folder, checkpoint, gap_diagnostics=False):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (checkpoint.stem + '.json')
    if not path.exists():
        temp = path.with_suffix('.partial.json')
        script = Path(__file__).with_name('evaluate_lateral_transitions.py')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
               'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
        with path.with_suffix('.log').open('a') as log:
            subprocess.run(['nice', '-n', '12', sys.executable, '-u', str(script),
                            '--checkpoint', str(checkpoint), '--output', str(temp),
                            *(['--matched-j6'] if gap_diagnostics else [])], cwd=ROOT,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        temp.replace(path)
    result = read(path)
    if (result.get('sha') != digest(checkpoint) or result.get('iteration') != int(checkpoint.stem.split('_')[1])
            or result.get('speed') != .25 or type(result.get('eligible')) is not bool
            or result.get('matched_j6', False) != gap_diagnostics
            or result.get('protocol') != 'V14_lateral025_transitions_v1' or result.get('physics_dt_s') != .005
            or result.get('minimum_target_fraction') != .95 or len(set(result.get('seeds', []))) != 6
            or not isinstance(result.get('reasons'), list) or result['eligible'] != (not result['reasons'])
            or set(result.get('results', {})) != {'nominal', 'train'}):
        raise ValueError(f'Invalid transition clearance summary for {checkpoint}')
    if gap_diagnostics:
        diagnostics = transition_diagnostics(result)
        diagnostics_path = path.with_suffix('.diagnostics.json')
        write(diagnostics_path, {key: result[key] for key in ('iteration', 'sha', 'speed', 'seeds', 'trials')} | diagnostics)
        return dict(report=str(diagnostics_path), eligible=diagnostics['eligible'], reasons=diagnostics['reasons'],
                    gap_measurements_only=True)
    return dict(eligible=result['eligible'], reasons=result['reasons'], report=str(path))


def trainer_status(run):
    runtime = run / 'runtime.json'
    try:
        log = read(runtime)
    except (FileNotFoundError, json.JSONDecodeError):
        return {'state': 'starting'}
    live = identity(log['pid'])
    if live and all(str(live[key]) == str(log[key]) for key in ('boot_id', 'start_ticks')):
        return {'state': 'running', **live}
    if (run / 'completed.json').exists():
        return {'state': 'completed', 'completion': read(run / 'completed.json')}
    return {'state': 'offline', **log}


def disk_status(run, checkpoints, reference_bytes, after, estimate_through, reference_stem):
    directory = next(p for p in (run, *run.parents) if p.exists())
    free = shutil.disk_usage(directory).free
    recent = []
    for iteration in sorted(checkpoints, reverse=True):
        try:
            stat = checkpoints[iteration].stat()
        except FileNotFoundError:
            continue
        # Do not estimate checkpoint size or saving rate from a file still being written.
        if stat.st_size and time.time() - stat.st_mtime >= 15:
            recent.append((iteration, stat))
            if len(recent) == 6:
                break
    size = recent[0][1].st_size if recent else reference_bytes
    latest_iteration = recent[0][0] if recent else after
    remaining_bytes = max(0, estimate_through // 100 - latest_iteration // 100) * size
    estimate = dict(
        free_bytes=free, checkpoint_bytes=size, checkpoint_bytes_source=(
            'latest_completed_save' if recent else f'{reference_stem}_reference'),
        last_checkpoint=recent[0][0] if recent else None, save_interval_iterations=100,
        space_for_next_checkpoint=free >= size, ckpt_only_days_until_full=None,
        estimated_through_iteration=estimate_through,
        projected_remaining_ckpt_only_bytes=remaining_bytes, space_for_projected_saves=free >= remaining_bytes)
    if len(recent) >= 2:
        last, first = recent[0], recent[-1]
        elapsed = last[1].st_mtime - first[1].st_mtime
        if elapsed > 0:
            mean_seconds = elapsed * 100 / (last[0] - first[0])
            mean_size = statistics.median(stat.st_size for _, stat in recent)
            estimate['ckpt_only_days_until_full'] = free * mean_seconds / mean_size / 86400
    return estimate


def watch(args):
    run, output = args.run.resolve(), args.output.resolve()
    baseline_path = args.reference.resolve()
    reference_sha256 = args.reference_sha256 or REFERENCE_HASHES.get(baseline_path.name)
    if reference_sha256 is None or digest(baseline_path) != reference_sha256:
        raise ValueError(f'Unrecognized V14 reference checkpoint: {baseline_path}')
    settings = dict(run=str(run), reference=str(baseline_path), reference_sha256=reference_sha256,
                    after=args.after, every=args.every)
    if args.lateral_foot_clearance:
        settings['lateral_foot_clearance'] = True
    gap_diagnostics = args.lateral_gap3_diagnostics_at_025
    strict_gap3 = args.lateral_gap3_at_025 or gap_diagnostics
    gate_speed = .25 if strict_gap3 else args.lateral_clearance_gate_speed
    if gap_diagnostics:
        settings['lateral_clearance_diagnostics'] = dict(speed=.25, conditions=['nominal', 'train'],
            physics_samples=True, gap_statistics_m=[.02, .03], include_transitions=True,
            gap_measurements_only=True)
    elif strict_gap3:
        settings['lateral_clearance_gate'] = dict(speed=.25, conditions=['nominal', 'train'],
            physics_samples=True, exclusive_min_gap_m=.02, min_fraction_strictly_above_3cm=.95,
            strict_transitions=True)
    elif gate_speed is not None:
        settings['lateral_clearance_gate'] = dict(speed=gate_speed, conditions=['nominal', 'train'],
                                                  physics_samples=True, min_gap_m=.02,
                                                  min_fraction_at_or_above_4cm=.95)
    settings_file = output / 'watch_config.json'
    if settings_file.exists() and read(settings_file) != settings:
        raise ValueError(f'Output already belongs to another evaluation schedule: {output}')
    write(settings_file, settings)
    watcher = identity(os.getpid())
    if strict_gap3:
        write(output / 'status.json', dict(utc=now(), state='evaluating_reference', supervisor=watcher,
            trainer=trainer_status(run), run=str(run), reference_iteration=int(baseline_path.stem.split('_')[1]),
            reference_sha256=reference_sha256, after=args.after, every=args.every))
    folder = output / 'evaluations'
    if args.reference_report:
        base = require_identity(read(args.reference_report), baseline_path)
    else:
        base = get_eval(folder, baseline_path)
    lateral_folder = output / 'lateral_clearance'
    lateral_reference = get_lateral_clearance(lateral_folder, baseline_path) if args.lateral_foot_clearance else None
    def get_gate_reports(checkpoint):
        return {condition: get_lateral_clearance(
                    output / 'clearance_gate' / condition, checkpoint, gate_speed, condition, True,
                    matched_j6=gap_diagnostics and condition == 'train')
                for condition in ('nominal', 'train')}
    gate_reference = get_gate_reports(baseline_path) if gate_speed is not None else None
    def grade_foot_clearance(checkpoint, reports):
        gate = clearance_gate(gate_reference, reports, strict_gap3, gap_diagnostics)
        if strict_gap3:
            transitions = get_lateral_transitions(output / 'clearance_transitions', checkpoint, gap_diagnostics)
            gate['steady_command_eligible'] = gate['eligible']
            gate['transitions'] = transitions
            gate['eligible'] = gate['eligible'] and transitions['eligible']
            gate['reasons'].extend(transitions['reasons'])
        return gate

    if gate_reference:
        write(output / 'reference_clearance_gate.json', grade_foot_clearance(baseline_path, gate_reference))
    reference_bytes = baseline_path.stat().st_size
    graded = {}
    failures = {}
    # Recover completed grades, including checkpoints since removed by retention.
    for path in folder.glob('model_*.grade.json'):
        grade = read(path)
        if (grade['reference_sha256'] == reference_sha256
                and grade.get('reference_iteration', base['iteration']) == base['iteration']):
            graded[grade['iteration']] = grade
    while True:
        checkpoints = {}
        for path in run.glob('model_*.pt'):
            suffix = path.stem.removeprefix('model_')
            if suffix.isdecimal():
                iteration = int(suffix)
                checkpoints[iteration] = path

        def publish(state, **detail):
            eligible = [grade for grade in graded.values() if grade['eligible']]
            recommended = max(eligible, key=lambda g: (g['score'], -g['iteration']), default=None)
            next_iteration = (args.after // args.every + 1) * args.every
            while next_iteration in graded:
                next_iteration += args.every
            latest = max(graded, default=None)
            if lateral_reference and latest is not None:
                detail['latest_lateral_clearance'] = graded[latest]['lateral_clearance']
            if gate_reference and latest is not None:
                detail['latest_clearance_gate'] = graded[latest]['clearance_gate']
            write(output / 'status.json', dict(
                utc=now(), state=state, supervisor=watcher, trainer=trainer_status(run),
                run=str(run), after=args.after, every=args.every, last_evaluated_iteration=latest,
                reference_iteration=base['iteration'], reference_sha256=reference_sha256,
                last_eligible=graded[latest]['eligible'] if latest is not None else None,
                recommended_iteration=recommended['iteration'] if recommended else None,
                next_iteration=next_iteration, evaluation_errors=failures,
                disk=disk_status(run, checkpoints, reference_bytes, args.after, args.estimate_through,
                                 baseline_path.stem), **detail))

        for iteration, checkpoint in sorted(checkpoints.items()):
            if iteration <= args.after or iteration % args.every or iteration in graded:
                continue
            if iteration in failures and time.time() < failures[iteration]['retry_after']:
                continue
            try:
                if time.time() - checkpoint.stat().st_mtime < 15:
                    continue
                publish('evaluating', iteration=iteration)
                grade = compare(base, get_eval(folder, checkpoint), separate_lateral=bool(gate_reference),
                                require_drift_gain=not strict_gap3)
                if gate_reference:
                    gate = grade_foot_clearance(checkpoint, get_gate_reports(checkpoint))
                    if strict_gap3:
                        grade['other_directions_eligible'] = grade['eligible']
                    grade['clearance_gate'] = gate
                    grade['eligible'] = grade['eligible'] and gate['eligible']
                    grade['reasons'].extend(gate['reasons'])
                if lateral_reference:
                    grade['lateral_clearance'] = compare_lateral_clearance(
                        lateral_reference, get_lateral_clearance(lateral_folder, checkpoint))
                write(folder / f'model_{iteration}.grade.json', grade)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                failures[iteration] = {'error': str(exc), 'retry_after': time.time() + 120}
                print(now(), f'evaluation {iteration} will be retried: {exc}', flush=True)
                continue
            failures.pop(iteration, None)
            graded[iteration] = grade
            print(now(), 'evaluated', iteration, 'eligible', grade['eligible'], flush=True)
        publish('watching')
        if args.once:
            return
        time.sleep(args.poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path, help='Active V14 trainer output directory')
    parser.add_argument('--reference', required=True, type=Path, help='Verified V14 reference checkpoint')
    parser.add_argument('--reference-sha256', help='Pinned parent checkpoint SHA-256 for the ±0.25 m/s profile')
    parser.add_argument('--reference-report', type=Path, help='Reuse and validate an existing baseline evaluation')
    parser.add_argument('--output', required=True, type=Path, help='Directory for this run’s grades and watcher status')
    parser.add_argument('--after', required=True, type=int, help='Evaluate multiples of --every strictly after this label')
    parser.add_argument('--every', type=int, default=500)
    parser.add_argument('--poll-seconds', type=int, default=20)
    parser.add_argument('--estimate-through', type=int, default=200000,
                        help='Reference iteration for disk-space projections only')
    parser.add_argument('--lateral-foot-clearance', action='store_true',
                        help='Compare left/right 0.3 m/s foot clearance and achieved speed with the reference')
    gates = parser.add_mutually_exclusive_group()
    gates.add_argument('--lateral-gap3-diagnostics-at-025', action='store_true',
                       help='Report 2/3 cm gap statistics at ±0.25 m/s without using them to select checkpoints')
    gates.add_argument('--lateral-gap3-at-025', action='store_true',
                       help='Require all physics samples >2 cm and ≥95%% >3 cm per side at ±0.25 m/s')
    gates.add_argument('--lateral-clearance-gate-speed', type=float,
                        help='Grade nominal and J6/independent-delay lateral trials at this command in m/s; '
                             'keep the old ±0.3 m/s lateral command only as an out-of-range diagnostic')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.every <= 0 or args.poll_seconds <= 0 or args.after < 0 or args.estimate_through < 0:
        parser.error('Expected a positive interval and nonnegative --after')
    if args.lateral_clearance_gate_speed is not None and not 0 < args.lateral_clearance_gate_speed <= .3:
        parser.error('Expected --lateral-clearance-gate-speed in (0, 0.3] m/s')
    if args.reference_sha256 is not None:
        if not (args.lateral_gap3_at_025 or args.lateral_gap3_diagnostics_at_025):
            parser.error('--reference-sha256 requires a ±0.25 m/s lateral evaluation')
        if len(args.reference_sha256) != 64 or any(c not in '0123456789abcdef' for c in args.reference_sha256):
            parser.error('Expected 64 lowercase hexadecimal characters in --reference-sha256')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch(args)


if __name__ == '__main__':
    main()
