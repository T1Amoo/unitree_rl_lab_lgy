"""Offline coverage/boundary audit of frozen identification and walking records."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/w1196'))
from compare_real_walk import load_csv, NAMES
from compare_support_trials import settled_zero


def main():
    out=ROOT/'reports/w1196_pace_audit_20261106';out.mkdir(exist_ok=True)
    folder=ROOT/'data/w1196_pace/fit_dataset_20261105'
    manifest=json.loads((folder/'manifest.json').read_text())
    fit=json.loads((ROOT/'deploy/policies/w1196_walk_v4_17000/pace_parameters.json').read_text())['joints']
    walk_folder=ROOT/'data/w1196_walk/20261106_v4_17000_hand_pressure/policy_csv'
    walks=[load_csv(p) for p in sorted(walk_folder.glob('*.csv'))]
    # Normal trials only for demand coverage; pressing changes the external load.
    walks=[walks[0],walks[2]]
    data=[]
    for j,name in enumerate(NAMES):
        clips=[]
        for entry in manifest['joints'][name]['fit']:
            path=folder/entry['file']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
            d=torch.load(path,map_location='cpu',weights_only=True)
            t=d['time'].numpy();q=d['dof_pos'][:,j].numpy();target=d['des_dof_pos'][:,j].numpy()
            # ZOH targets: interval slope is demand per 5 ms, not continuous motor velocity.
            target_velocity=np.diff(target)/np.diff(t)
            clips.append(dict(group=entry['group'],target_half_range_deg=float(np.degrees(np.ptp(target)/2)),
                target_min_max_deg=np.degrees([target.min(),target.max()]).tolist(),
                target_slope_abs_p99_rad_s=float(np.quantile(abs(target_velocity),.99)),
                measured_speed_abs_p99_rad_s=float(np.quantile(abs(d['dof_vel'][:,j].numpy()),.99)),
                moving_base=not d['quality']['fixed_base_accepted']))
        ws=[]
        for d in walks:
            m=settled_zero(d);q=d['target'][m,j]
            velocity=np.diff(d['target'][:,j])/np.diff(d['time'])
            vm=m[1:]&m[:-1]
            ws.append(dict(target_p01_p99_half_range_deg=float(np.degrees(np.diff(np.quantile(q,[.01,.99]))[0]/2)),
                target_p01_p99_deg=np.degrees(np.quantile(q,[.01,.99])).tolist(),
                target_slope_abs_p99_rad_s=float(np.quantile(abs(velocity[vm]),.99)),
                measured_speed_abs_p99_rad_s=float(np.quantile(abs(d['dq'][m,j]),.99))))
        p=fit[name];bounds={'armature':[1e-5,.02 if name.endswith('6') else .2],
            'viscous_friction':[0.,1.5],'static_dynamic_friction':[0.,1.], 'command_delay_steps':[0.,6.]}
        normalized={k:(p[k]-lo)/(hi-lo) for k,(lo,hi) in bounds.items()}
        data.append(dict(joint=name,fit_clips=clips,normal_walk_trials=ws,parameters=p,bounds=bounds,
            normalized_bound_position=normalized,
            near_boundary={k:('lower' if v<=.01 else 'upper' if v>=.99 else None) for k,v in normalized.items()}))
    result=dict(joints=data,assumptions=['No use of group 7 for parameter selection.',
        'Fit maximum range versus walking p01-p99 range; different demand waveforms, not a fitted transfer comparison.',
        'Published target slopes differ from true continuous velocity; measured encoder speeds are also reported.',
        'Near boundary means within 1 percent of original search span; does not establish the true parameter.'])
    (out/'coverage.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(3,1,figsize=(13,11),layout='constrained');x=np.arange(12)
    fa=[max(c['target_half_range_deg'] for c in d['fit_clips']) for d in data]
    wa=[np.mean([w['target_p01_p99_half_range_deg'] for w in d['normal_walk_trials']]) for d in data]
    fv=[max(c['measured_speed_abs_p99_rad_s'] for c in d['fit_clips']) for d in data]
    wv=[np.mean([w['measured_speed_abs_p99_rad_s'] for w in d['normal_walk_trials']]) for d in data]
    for ax,a,b,label in [(axes[0],fa,wa,'Target half-range [deg]'),(axes[1],fv,wv,'Measured speed |dq| p99 [rad/s]')]:
        ax.bar(x-.2,a,.4,label='Identification: maximum across 6 clips');ax.bar(x+.2,b,.4,label='Normal walking: mean of 2 trials')
        ax.set_xticks(x,NAMES);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    keys=list(data[0]['normalized_bound_position']);z=np.array([[d['normalized_bound_position'][k] for d in data] for k in keys])
    im=axes[2].imshow(z,aspect='auto',vmin=0,vmax=1,cmap='coolwarm');axes[2].set_xticks(x,NAMES);axes[2].set_yticks(range(4),keys)
    for i in range(4):
        for j in range(12):axes[2].text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=axes[2],label='Position within original parameter bounds');axes[2].set_title('0 = lower bound; 1 = upper bound (not confidence intervals)')
    fig.savefig(out/'coverage_bounds.png',dpi=150);plt.close(fig)
    for d,aa,bb,v1,v2 in zip(data,fa,wa,fv,wv):print(d['joint'],round(aa,2),round(bb,2),round(v1,3),round(v2,3),d['near_boundary'])


if __name__=='__main__':main()
