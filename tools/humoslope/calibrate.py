"""Calibrate swing FLEXION from successful Stage-I simulation rollouts, not real PACE data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def fit(csv_path, metadata):
    csv_path = Path(csv_path)
    if metadata.get('stage') != 1 or not metadata.get('checkpoint_sha256'):
        raise ValueError('Calibration requires identified Stage-I rollouts')
    if metadata.get('successful_episodes',0)<3:
        raise ValueError('Need at least three completed slope-track traversals')
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != metadata['csv_sha256']:
        raise ValueError('Rollout CSV hash mismatch')
    selected = []
    with csv_path.open() as stream:
        for row in csv.DictReader(stream):
            if (float(row['command_x']) <= .1 or abs(float(row['command_y'])) > .04
                    or abs(float(row['command_yaw'])) > .1 or float(row['progress_ratio']) < .5
                    or float(row['tilt_rad']) > .5 or float(row['plane_valid']) != 1):
                continue
            angle = float(row['grade_rad'])
            if not np.deg2rad(1) < angle <= np.deg2rad(15.1):
                continue
            for side, other in [('R','L'), ('L','R')]:
                if float(row[f'force_{side}']) < 5 <= float(row[f'force_{other}']):
                    selected.append((angle, float(row[f'hip_flexion_{side}'])))
    a = np.asarray(selected)
    if len(a) < 90 or not np.isfinite(a).all():
        raise ValueError('Need at least 90 finite successful swing samples')
    bins = []
    for low, high in [(1,5),(5,10),(10,15.1)]:
        b = a[(a[:,0]>=np.deg2rad(low)) & (a[:,0]<np.deg2rad(high))]
        if len(b) < 30:
            raise ValueError(f'Insufficient slope coverage in {low}..{high} deg: {len(b)} samples')
        bins.append(b)
    fits = {}
    x = np.array([np.median(b[:,0]) for b in bins])
    for percentile in (75,80,85,90):
        y = np.array([np.percentile(b[:,1], percentile) for b in bins])
        slope, intercept = np.polyfit(x,y,1)
        predicted = intercept+slope*np.array([0,np.deg2rad(15)])
        if np.any(np.abs(predicted)>1.2):
            raise ValueError('Swing reference outside conservative hip range')
        fits[str(percentile)] = {'beta0':float(intercept), 'beta1':float(slope),
                                'bin_upper_quantiles':y.tolist()}
    return dict(schema='w1196_humoslope_swing_v1', accepted=True,
        source='stage1_simulation_calibration', checkpoint_sha256=metadata['checkpoint_sha256'],
        pace_sha256=metadata['pace_sha256'], csv_sha256=metadata['csv_sha256'],
        convention='hip_flexion=-joint_1_rad', fit_grade_max_deg=15,
        samples_per_bin=[len(b) for b in bins], bin_center_rad=x.tolist(),
        selected_percentile=80, selected=fits['80'], sensitivity=fits,
        limitation='Correlated rollout samples; this is a soft gait prior, not an actuator refit.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rollout',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); result=fit(a.rollout,json.loads(a.rollout.with_suffix('.json').read_text()))
    if a.output.exists(): raise FileExistsError(a.output)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['selected']))
