"""Compare operator-labelled walking trials offline; never connects to hardware."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import welch
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compare_real_walk import NAMES, load_csv, roll_pitch


def blocks(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def settled_zero(data):
    t = data['time']
    mask = (t >= 2.) & (t < t[-1] - 1.)
    last_nonzero = -np.inf
    for i in range(len(t)):
        if np.max(np.abs(data['command'][i])) > 1e-5:
            last_nonzero = t[i]
        mask[i] &= t[i] - last_nonzero >= 1.
    return mask


def statistics(data, mask):
    error = data['q'][mask] - data['target'][mask]
    gyro = data['omega'][mask]
    rp = np.degrees(roll_pitch(data['gravity'][mask]))
    kp = np.tile([300.] * 5 + [50.], 2)
    kd = np.tile([5.] * 5 + [1.], 2)
    limit = np.tile([26.] * 5 + [5.8], 2)
    proxy = -kp * error - kd * data['dq'][mask]
    return dict(samples=int(mask.sum()), nominal_duration_s=float(mask.sum() * .02),
        gyro_vector_rms_rad_s=float(np.sqrt(np.mean(np.sum(gyro**2, axis=1)))),
        gyro_xyz_rms_rad_s=np.sqrt(np.mean(gyro**2, axis=0)).tolist(),
        roll_pitch_std_deg=rp.std(0).tolist(),
        tracking_rmse_deg=np.degrees(np.sqrt(np.mean(error**2, axis=0))).tolist(),
        tracking_all_joint_rmse_deg=float(np.degrees(np.sqrt(np.mean(error**2)))),
        tracking_bias_deg=np.degrees(error.mean(0)).tolist(),
        ideal_pd_exceeds_training_limit_fraction=np.mean(np.abs(proxy) > limit, axis=0).tolist(),
        ideal_pd_caveat='Computed Kp*(published_target-q)-Kd*dq, not measured torque or proof of hardware saturation.')


def spectrum(data, mask):
    spectra = []; weights = []
    # Each segment is resampled separately: gaps are never joined into false oscillations.
    for lo, hi in blocks(mask):
        if data['time'][hi-1] - data['time'][lo] < 2.:
            continue
        grid = np.arange(data['time'][lo], data['time'][hi-1], .02)
        gyro = np.column_stack([np.interp(grid, data['time'][lo:hi], data['omega'][lo:hi, j]) for j in range(3)])
        f, power = welch(gyro, fs=50., nperseg=100, nfft=200, axis=0, detrend='constant')
        spectra.append(power.sum(1)); weights.append(len(grid))
    psd = np.average(spectra, weights=weights, axis=0)
    bands = {}
    for lo, hi in [(0.5, 2), (2, 4), (4, 8), (8, 20)]:
        selected = (f >= lo) & (f <= hi)
        bands[f'{lo:g}_{hi:g}_Hz'] = float(np.sqrt(trapezoid(psd[selected], f[selected])))
    return f, psd, bands


def gait_response(data, mask):
    """Periodic target/feedback ratio, not an isolated actuator transfer function."""
    numerator=np.zeros(12,dtype=complex); denominator=np.zeros(12); weights=0
    for lo,hi in blocks(mask):
        t=data['time'][lo:hi]
        if t[-1]-t[0]<2.: continue
        w=2*np.pi/.6
        basis=np.column_stack([np.ones(len(t)),np.cos(w*t),np.sin(w*t),np.cos(2*w*t),np.sin(2*w*t)])
        a=np.linalg.lstsq(basis,data['target'][lo:hi],rcond=None)[0]
        b=np.linalg.lstsq(basis,data['q'][lo:hi],rcond=None)[0]
        target=a[1]-1j*a[2]; actual=b[1]-1j*b[2]
        numerator+=len(t)*actual*np.conj(target);denominator+=len(t)*abs(target)**2;weights+=len(t)
    h=numerator/np.maximum(denominator,1e-20)
    return dict(frequency_Hz=1/.6,amplitude_ratio=abs(h).tolist(),
        phase_equivalent_lag_ms=(-np.angle(h)/(2*np.pi/.6)*1000).tolist(),
        target_amplitude_deg=np.degrees(np.sqrt(denominator/weights)).tolist(),
        caveat='Periodic motion under contact and policy feedback, not an isolated actuator fit; small target amplitudes are unreliable.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--replays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.recording/'manifest.json').read_text())
    assert hashlib.sha256((args.recording/'events.jsonl').read_bytes()).hexdigest() == manifest['events_sha256']
    entries = manifest['policy_csv_snapshots']
    assert len(entries) == 3, 'This comparison expects the three operator-confirmed sessions.'
    labels = ['Normal 1', 'Downward hand force', 'Normal 3']
    results = dict(operator_annotation='User confirmed first and third sessions normal; second session downward hand force; separate policy starts.',
        annotation_source='conversation, 2026-11-06; session-level labels, no measured force or exact within-session transitions',
        selection='Zero vx/vy/yaw; omit first 2 s and final 1 s, and first 1 s after any nonzero command.',
        checkpoint_sha256=manifest['checkpoint_sha256'], joint_names=NAMES,
        data_integrity={'all_sha256_verified': True, 'counts': manifest['counts'], 'rates_hz': manifest['rates_hz'],
            'max_receive_gap_s': manifest['max_receive_gap_s'], 'dropped_by_writer_queue': manifest['dropped_by_writer_queue'],
            'writer_errors': manifest['writer_errors'], 'invalid_messages': manifest['invalid_messages']},
        trials=[])
    fig, axes = plt.subplots(4, 3, figsize=(16, 11), sharex='col', sharey='row', layout='constrained')
    spectra = []; real_metrics = []; sim_metrics = []; data_all = []
    for i, (entry, label) in enumerate(zip(entries, labels)):
        csv = args.recording/'policy_csv'/entry['file']
        assert hashlib.sha256(csv.read_bytes()).hexdigest() == entry['sha256']
        data = load_csv(csv); data_all.append(data)
        t = data['time']; mask = settled_zero(data)
        stat = statistics(data, mask); real_metrics.append(stat)
        common = (t >= 2.) & (t < 5.)
        assert np.max(np.abs(data['command'][common])) < 1e-5
        f, psd, bands = spectrum(data, mask); spectra.append((f, psd))
        replay_dir = args.replays/f'trial_{i+1}'
        replay = json.loads((replay_dir/'analysis.json').read_text())
        sim = np.load(replay_dir/'pace_closed_loop.npz'); st = sim['time']; state = sim['states']
        # Restrict both real and sim to the same steady-zero sections and simulated duration.
        sm = np.zeros(len(st), dtype=bool)
        for lo, hi in blocks(mask):
            sm |= (st >= t[lo]) & (st <= t[hi-1])
        sd = dict(time=st, q=state[:, :12], dq=state[:, 12:24], target=state[:, 37:49],
            omega=state[:, 28:31], gravity=state[:, 31:34])
        ss = statistics(sd, sm); ss['nominal_duration_s'] = float(sm.sum() * .005)
        paired_real = statistics(data, mask & (t <= st[-1]))
        sim_metrics.append(ss)
        short_summary = {}
        for variant in ['pace', 'original']:
            short_summary[variant] = {}
            for horizon in [.05, .1, .2]:
                errors = []
                for row in replay[variant+'_short_replays']:
                    if row['horizon'] != horizon: continue
                    interval = (t >= row['start']) & (t <= row['start'] + horizon)
                    if interval.any() and mask[interval].all(): errors.append(row['error_rad'])
                e = np.asarray(errors)
                short_summary[variant][str(horizon)] = dict(windows=len(e),
                    joint_prediction_rmse_deg=np.degrees(np.sqrt(np.mean(e**2, axis=0))).tolist(),
                    all_joint_prediction_rmse_deg=float(np.degrees(np.sqrt(np.mean(e**2)))))
        result = dict(label=label, csv=entry['file'], sha256=entry['sha256'], rows=len(t), duration_s=float(t[-1]-t[0]),
            selected_intervals=[[float(t[lo]), float(t[hi-1])] for lo, hi in blocks(mask)], steady_zero=stat,
            gait_response_real=gait_response(data,mask),gait_response_sim=gait_response(sd,sm),
            common_2_to_5_s=statistics(data, common), gyro_spectral_band_rms_rad_s=bands,
            policy_audit=replay['policy_audit'], policy_interval_ms=replay['policy_interval_ms'],
            pace_closed_loop_no_hand_force=ss, paired_real_within_sim_duration=paired_real,
            simulation_fall_time=replay['pace_closed_loop']['fall_time_csv'],
            original_plant_simulation_fall_time=replay['original_closed_loop']['fall_time_csv'],
            short_horizon_prediction=short_summary)
        results['trials'].append(result)
        axes[0, i].set_title(f'{i+1}. {label} | {t[-1]:.1f} s')
        for j, name in enumerate(['vx', 'vy', 'yaw']): axes[0, i].plot(t, data['command'][:, j], label=name)
        rp = np.degrees(roll_pitch(data['gravity']))
        for j, name in enumerate(['roll', 'pitch']): axes[1, i].plot(t, rp[:, j], label=name, linewidth=.8)
        axes[2, i].plot(t, np.linalg.norm(data['omega'], axis=1), linewidth=.7, label='real')
        axes[2, i].plot(st, np.linalg.norm(state[:, 28:31], axis=1), linewidth=.7, alpha=.8, label='PACE sim, no hand')
        axes[3, i].plot(t, np.degrees(np.sqrt(np.mean((data['q']-data['target'])**2, axis=1))), linewidth=.7)
        for lo, hi in blocks(mask):
            for ax in axes[:, i]: ax.axvspan(t[lo], t[hi-1], color='green', alpha=.08, zorder=-1)
        axes[3, i].set_xlabel('Seconds since this policy start')
    for ax, text in zip(axes[:, 0], ['Velocity command\n[m/s, rad/s]', 'Roll / pitch [deg]', 'Angular speed norm [rad/s]', '12-joint tracking RMS [deg]']): ax.set_ylabel(text)
    for ax in axes.flat: ax.grid(alpha=.2)
    for ax in axes[:3, 0]: ax.legend(fontsize=8)
    fig.suptitle('V4 17000: operator-labelled normal / downward force / normal\nGreen = settled zero-command selection; simulation does not include hand force')
    fig.savefig(args.output/'three_trials.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
    x = np.arange(3)
    axes[0, 0].bar(x, [m['gyro_vector_rms_rad_s'] for m in real_metrics], color=['C0', 'C1', 'C2'])
    axes[0, 0].set_xticks(x, labels); axes[0, 0].set_ylabel('Angular velocity vector RMS [rad/s]')
    axes[0, 0].set_title('Settled zero command: body motion')
    for i, m in enumerate(real_metrics):
        axes[0, 1].bar(np.arange(12)+(i-1)*.25, m['tracking_rmse_deg'], width=.25, label=labels[i])
    axes[0, 1].set_xticks(np.arange(12), NAMES); axes[0, 1].set_ylabel('Target - measured angle RMS [deg]'); axes[0, 1].legend(fontsize=8)
    for label, (f, psd) in zip(labels, spectra): axes[1, 0].semilogy(f, psd, label=label)
    axes[1, 0].set_xlim(0, 20); axes[1, 0].set_xlabel('Frequency [Hz]'); axes[1, 0].set_ylabel('Sum of XYZ gyro PSD [(rad/s)^2/Hz]'); axes[1, 0].legend(fontsize=8)
    for i, result in enumerate(results['trials']):
        axes[1, 1].bar(i-.18, result['paired_real_within_sim_duration']['tracking_all_joint_rmse_deg'], width=.35, color='C0', label='Real, paired windows' if i==0 else None)
        axes[1, 1].bar(i+.18, result['pace_closed_loop_no_hand_force']['tracking_all_joint_rmse_deg'], width=.35, color='C3', label='PACE closed loop, no hand' if i==0 else None)
    axes[1, 1].set_xticks(x, labels); axes[1, 1].set_ylabel('12-joint tracking RMS [deg]'); axes[1, 1].legend(fontsize=8)
    for ax in axes.flat: ax.grid(axis='y', alpha=.2)
    fig.savefig(args.output/'comparison.png', dpi=160); plt.close(fig)
    # Inspect high-rate health independently of the 50 Hz policy CSVs.
    ages=[]; status=[]; temp=[]; warning=[]; counts={}
    for line in (args.recording/'events.jsonl').open():
        e=json.loads(line); k=e['kind']; counts[k]=counts.get(k,0)+1
        if k=='health':
            h=np.asarray(e['values']).reshape(12,4);ages.append(h[:,0]);status.append(h[:,1]);temp.append(h[:,2:])
        elif k=='warning': warning.append(e)
    assert counts == manifest['counts']
    results['data_integrity']['health_age_ms_p50_p99_max']=np.percentile(np.asarray(ages)*1000,[50,99,100]).tolist()
    results['data_integrity']['health_status_codes']=np.unique(status).tolist()
    results['data_integrity']['temperature_max_per_joint']=np.max(temp,axis=0).tolist()
    results['data_integrity']['warnings']=warning
    results['limitations']=[
        'Session labels supplied by operator; no force sensor or motion capture.',
        'Primary comparison is zero-command stepping, not a matched nonzero-speed walking test.',
        'Measured base linear velocity and contact forces unavailable; replay starts with zero linear velocity and inferred base height.',
        'Hand force is absent from simulation; results cannot separate downward preload, hand damping, or incidental stabilizing moment.',
        'All variants use the V4 17000 policy; original plant is a dynamics ablation, not a V2 policy comparison.',
        'Each condition measured once; samples are temporally correlated. Reductions are descriptive, not confidence intervals.']
    (args.output/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
