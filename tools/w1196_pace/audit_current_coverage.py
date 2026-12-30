"""Audit frozen fit groups 1..6 against recorded V6/colleague walking; no robot I/O."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/w1196_pace_coverage_20261107'
NAMES = [f'{side}{i}' for side in 'LR' for i in range(1, 7)]
OLD = ROOT / 'data/w1196_pace/fit_dataset_20261105'
NEW = ROOT / 'data/w1196_pace/retest_dataset_20261106'
FIT = ROOT / 'reports/w1196_pace_retest_20261106/official_retest_fit'
COLLEAGUE = ROOT / 'reports/w1196_baseline2_colleague_20261107/real_comparison'
WALKS = {
    'v6': ROOT / 'reports/w1196_v6_20200/real_analysis_145229/v6_20200_replug_20261107_145122',
    'colleague': COLLEAGUE / 'baseline2_colleague_91600_20261107_152315',
}
HASHES = {}


def digest(path):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    HASHES[str(path.relative_to(ROOT))] = sha
    return sha


def read(path):
    digest(path)
    return json.loads(path.read_text())


def stats(q, dq, target, kp, kd):
    ideal_pd = kp * (target - q) - kd * dq
    return dict(samples=len(q), q_min_max_rad=[float(q.min()), float(q.max())],
        q_p01_p99_rad=np.quantile(q, [.01, .99]).tolist(),
        target_min_max_rad=[float(target.min()), float(target.max())],
        target_p01_p99_rad=np.quantile(target, [.01, .99]).tolist(),
        speed_abs_p95_p99_max=np.quantile(abs(dq), [.95, .99, 1.]).tolist(),
        ideal_pd_abs_p95_p99_max=np.quantile(abs(ideal_pd), [.95, .99, 1.]).tolist())


def load_walk(folder):
    manifest = read(folder / 'manifest.json')
    entry = manifest['policy_csv_snapshots'][0]
    path = folder / 'policy_csv' / entry['file']
    assert digest(path) == entry['sha256']
    a = np.genfromtxt(path, delimiter=',', names=True)
    array = lambda prefix: np.column_stack([a[prefix + str(i)] for i in range(12)])
    data = dict(t=a['t'], q=array('q'), dq=array('qd'), target=array('pub'))
    assert np.all(np.diff(data['t']) > 0)
    tilt = np.degrees(np.arccos(np.clip(-a['gz'], -1, 1)))
    bad = np.flatnonzero(tilt > 30)
    t = data['t']
    safe = (t >= 2) & (t < t[-1] - 1)
    if len(bad):
        safe &= t < t[bad[0]] - 1
    moving = (abs(a['cmd_vx']) > 1e-5) | (abs(a['cmd_vy']) > 1e-5) | (abs(a['cmd_yaw']) > 1e-5)
    last_moving = np.maximum.accumulate(np.where(moving, t, -1e9))
    zero = safe & ~moving & ((t - last_moving) >= 1.)
    data.update(masks={'all_prefall': safe, 'zero': zero, 'moving_or_transition': safe & ~zero},
        selection=dict(duration_s=float(t[-1]), selected_s=float(safe.sum() * .02),
                       first_tilt_over_30_s=float(t[bad[0]]) if len(bad) else None))
    return data


def main():
    OUT.mkdir(exist_ok=True)
    old, new = read(OLD / 'manifest.json'), read(NEW / 'manifest.json')
    params = read(FIT / 'pace_parameters.json')
    contract = read(ROOT / 'reports/w1196_v5_20261106/official_fit/contract.json')
    old_best = read(ROOT / 'reports/w1196_v5_20261106/official_fit/best_fit_only.json')['parameters']
    new_best = read(FIT / 'best_fit_only.json')['parameters']
    assert digest(NEW / 'manifest.json') == params['manifest_sha256']
    assert digest(OLD / 'manifest.json') == contract['manifest_sha256']
    walks = {k: load_walk(v) for k, v in WALKS.items()}
    rows, plots = [], {}
    for j, name in enumerate(NAMES):
        folder, manifest = (NEW, new) if name in new['joints'] else (OLD, old)
        clips, series = [], []
        kp, kd = (50., 1.) if name.endswith('6') else (300., 5.)
        for entry in manifest['joints'][name]['fit']:
            assert 1 <= entry['group'] <= 6
            path = folder / entry['file']
            assert digest(path) == entry['sha256']
            d = torch.load(path, map_location='cpu', weights_only=True)
            assert d['dataset_use'] == 'fit' and d['active_joint'] == name and d['joint_names'] == NAMES
            assert d['quality']['raw_sha256'] == entry['raw_sha256']
            q, dq, target = [d[k][:, j].numpy() for k in ('dof_pos', 'dof_vel', 'des_dof_pos')]
            assert all(np.isfinite(x).all() for x in (q, dq, target))
            series.append((q, dq, target))
            s = stats(q, dq, target, kp, kd)
            s.update(group=entry['group'], file=entry['file'],
                     origin=entry.get('origin', 'previous'), fixed_base_screen=d['quality']['fixed_base_accepted'])
            clips.append(s)
        q, dq, target = [np.concatenate([s[i] for s in series]) for i in range(3)]
        plots[name] = (q, dq)
        summary = stats(q, dq, target, kp, kd)
        summary['max_clip_speed_p99'] = max(s['speed_abs_p95_p99_max'][1] for s in clips)
        summary['fit_records'] = len(clips)
        summary['fixed_base_screen_records'] = sum(s['fixed_base_screen'] for s in clips)
        heldout = []
        for entry in manifest['joints'][name]['validation']:
            assert entry['group'] == 7
            path = folder / entry['file']
            assert digest(path) == entry['sha256']
            d = torch.load(path, map_location='cpu', weights_only=True)
            assert d['dataset_use'] == 'validation' and d['active_joint'] == name
            hq, hdq, ht = [d[k][:, j].numpy() for k in ('dof_pos', 'dof_vel', 'des_dof_pos')]
            s = stats(hq, hdq, ht, kp, kd)
            s.update(file=entry['file'], role='validation_only')
            heldout.append(s)
        observed_speed_max = max(s['speed_abs_p95_p99_max'][2] for s in [summary, *heldout])
        observed_target_range = [min(s['target_min_max_rad'][0] for s in [summary, *heldout]),
                                 max(s['target_min_max_rad'][1] for s in [summary, *heldout])]
        result = dict(joint=name, fit=summary, clips=clips, holdout_coverage=heldout,
                      all_observed_speed_max=observed_speed_max,
                      all_observed_target_range_rad=observed_target_range, walking={})
        lo, hi = summary['target_min_max_rad']
        qlo, qhi = summary['q_min_max_rad']
        max_speed = summary['speed_abs_p95_p99_max'][2]
        robust_speed = summary['max_clip_speed_p99']
        for key, data in walks.items():
            groups = {}
            for part, mask in data['masks'].items():
                qw, dqw, tw = [data[k][mask, j] for k in ('q', 'dq', 'target')]
                s = stats(qw, dqw, tw, kp, kd)
                s.update(speed_over_fit_max_fraction=float(np.mean(abs(dqw) > max_speed)),
                    speed_over_all_observed_max_fraction=float(np.mean(abs(dqw) > observed_speed_max)),
                    speed_over_fit_clip_p99_fraction=float(np.mean(abs(dqw) > robust_speed)),
                    target_outside_fit_range_fraction=float(np.mean((tw < lo) | (tw > hi))),
                    target_outside_fit_range_by_2deg_fraction=float(np.mean((tw < lo - np.radians(2)) | (tw > hi + np.radians(2)))),
                    measured_outside_fit_range_fraction=float(np.mean((qw < qlo) | (qw > qhi))),
                    speed_over_5_fraction=float(np.mean(abs(dqw) > 5.)),
                    speed_over_6_fraction=float(np.mean(abs(dqw) > 6.)))
                # Published target minus current feedback: diagnostic only, not measured torque.
                ideal = kp * (tw - qw) - kd * dqw
                vmax, effort = (29., 5.8) if name.endswith('6') else (6., 26.)
                v = np.clip(dqw, -2 * vmax, 2 * vmax)
                upper = np.minimum(effort, effort * (1 - v / vmax))
                lower = np.maximum(-effort, effort * (-1 - v / vmax))
                s['ideal_pd_outside_dc_envelope_fraction'] = float(np.mean((ideal > upper) | (ideal < lower)))
                groups[part] = s
            result['walking'][key] = groups
        lower, upper = np.array(contract['bounds_lower'][j]), np.array(contract['bounds_upper'][j])
        fields = ['armature', 'viscous_friction', 'static_dynamic_friction', 'command_delay_steps']
        # Physical continuous fit value, before its discrete delay is rounded.
        values = new_best[new['joint_order'].index(name)] if name in new['joints'] else old_best[j]
        assert np.allclose(values[:3], [params['joints'][name][k] for k in fields[:3]])
        position = (np.array(values) - lower) / (upper - lower)
        result['parameters'] = params['joints'][name]
        result['search_bounds'] = {k: [float(a), float(b)] for k, a, b in zip(fields, lower, upper)}
        result['bound_position'] = dict(zip(fields, position.tolist()))
        result['near_bounds'] = {k: 'lower' if x <= .01 else 'upper' if x >= .99 else None for k, x in zip(fields, position)}
        rows.append(result)
    result = dict(joints=rows, walking_selection={k: d['selection'] for k, d in walks.items()},
        assumptions=[
            'Groups 1..6 define the fit envelope. Group 7 coverage is reported separately as existing validation evidence; no refitting/model selection is performed.',
            'Frozen fit tensors are 200 Hz, walking CSV 50 Hz; sampled extrema are not guaranteed hardware extrema.',
            'Exclude first 2 s, last 1 s, and the 1 s before first tilt over 30 deg; compare all prefall and zero command separately.',
            'Coverage of marginal q/dq ranges is necessary, not sufficient for joint load/contact/generalization.',
            'Ideal PD and model DC-envelope fractions are calculations, not calibrated measured torque or hardware saturation.',
            'Bound proximity is 1 percent of search span, not a confidence interval or proof of true parameter.'],
        training_or_hardware_modified=False, parameters_sha256=digest(FIT / 'pace_parameters.json'))
    (OUT / 'coverage.json').write_text(json.dumps(result, indent=2) + '\n')
    flat = []
    for r in rows:
        v, c = [r['walking'][k]['all_prefall'] for k in ('v6', 'colleague')]
        flat.append(dict(joint=r['joint'], fit_speed_p99=r['fit']['max_clip_speed_p99'],
            all_observed_speed_max=r['all_observed_speed_max'],
            fit_speed_max=r['fit']['speed_abs_p95_p99_max'][2], v6_speed_p99=v['speed_abs_p95_p99_max'][1],
            colleague_speed_p99=c['speed_abs_p95_p99_max'][1], v6_speed_outside_pct=v['speed_over_fit_max_fraction']*100,
            colleague_speed_outside_pct=c['speed_over_fit_max_fraction']*100,
            fit_target_min_deg=np.degrees(r['fit']['target_min_max_rad'][0]),
            fit_target_max_deg=np.degrees(r['fit']['target_min_max_rad'][1]),
            v6_target_min_p01_deg=np.degrees(v['target_p01_p99_rad'][0]),v6_target_max_p99_deg=np.degrees(v['target_p01_p99_rad'][1]),
            v6_target_outside_by_2deg_pct=v['target_outside_fit_range_by_2deg_fraction']*100))
    with (OUT / 'coverage.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), layout='constrained')
    x = np.arange(12)
    for k, (field, label) in enumerate([('fit_speed_p99','ID: largest clip p99'),('v6_speed_p99','V6: prefall p99'),('colleague_speed_p99','Colleague: prefall p99')]):
        axes[0].bar(x+(k-1)*.25,[r[field] for r in flat],width=.25,label=label)
    axes[0].set_xticks(x,NAMES);axes[0].set_ylabel('Measured |dq| [rad/s]');axes[0].legend();axes[0].grid(axis='y',alpha=.2)
    for k,(key,label,color) in enumerate([('fit','ID target extrema','#555555'),('v6','V6 target p01..p99','#d55e00'),('colleague','Colleague target p01..p99','#0072b2')]):
        for i,r in enumerate(rows):
            span=r['fit']['target_min_max_rad'] if key=='fit' else r['walking'][key]['all_prefall']['target_p01_p99_rad']
            axes[1].plot(np.degrees(span),[i+(k-1)*.2]*2,color=color,lw=2,label=label if i==0 else None)
    axes[1].set_yticks(x,NAMES);axes[1].set_xlabel('Published joint target [deg]');axes[1].legend();axes[1].grid(alpha=.2)
    fig.suptitle('Identification groups 1..6 vs real motion | marginal coverage, not loaded validation')
    fig.savefig(OUT/'coverage.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(16,11),layout='constrained')
    for i,(ax,r) in enumerate(zip(axes.flat,rows)):
        q,dq=plots[r['joint']];step=max(1,len(q)//6000)
        ax.scatter(np.degrees(q[::step]),dq[::step],s=2,c='#999999',alpha=.25,label='ID fit')
        for key,color in [('colleague','#0072b2'),('v6','#d55e00')]:
            d=walks[key];mask=d['masks']['all_prefall']
            ax.scatter(np.degrees(d['q'][mask,i][::3]),d['dq'][mask,i][::3],s=2,c=color,alpha=.3,label=key)
        ax.set_title(r['joint']);ax.set_xlabel('Encoder q [deg]');ax.set_ylabel('Encoder dq [rad/s]');ax.grid(alpha=.15)
    axes[0,0].legend(markerscale=3,fontsize=8);fig.suptitle('Measured joint state coverage: changing load remains unobserved')
    fig.savefig(OUT/'state_coverage.png',dpi=160);plt.close(fig)
    digest(Path(__file__).resolve())
    (OUT/'source_sha256.json').write_text(json.dumps(HASHES,indent=2)+'\n')
    for r in flat:print(r)


if __name__ == '__main__':
    main()
