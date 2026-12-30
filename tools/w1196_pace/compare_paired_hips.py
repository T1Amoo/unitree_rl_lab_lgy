"""Matched L1 table-vs-suspended-pair curves; no time-lag compensation."""
import argparse,csv,hashlib,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from dataset import convert
from paired_hips import NAMES,DT,load_plan,PROFILE,completed_records


def response(data,joint,wave):
    j=NAMES.index(joint);t=np.asarray(data['time'])
    steady=(t>=wave.before+wave.taper)&(t<=wave.before+wave.duration-wave.taper)
    q=data['dof_pos'][:,j];u=data['des_dof_pos'][:,j];v=data['dof_vel'][:,j];err=q-u
    result=dict(tracking_rmse_rad=float(np.sqrt(np.mean(err**2))),tracking_p95_rad=float(np.quantile(abs(err),.95)),
        measured_peak_speed_rad_s=float(abs(v).max()),measured_p99_speed_rad_s=float(np.quantile(abs(v),.99)),
        angle_range_rad=[float(q.min()),float(q.max())])
    if wave.f0==wave.f1 and steady.sum()>100:
        frequencies=[wave.f0*(i+1) for i in range(len(wave.harmonics))]
        columns=[np.ones(steady.sum())]
        for f in frequencies:columns.extend([np.sin(2*np.pi*f*t[steady]),np.cos(2*np.pi*f*t[steady])])
        design=np.column_stack(columns);cu=np.linalg.lstsq(design,u[steady],rcond=None)[0];cq=np.linalg.lstsq(design,q[steady],rcond=None)[0]
        spectrum=[]
        for k,f in enumerate(frequencies):
            a,b=cu[1+2*k:3+2*k];c,d=cq[1+2*k:3+2*k];amp=np.hypot(a,b)
            phase=float(np.angle(complex(c,d)/complex(a,b))) if amp>1e-6 else None
            spectrum.append(dict(hz=f,amplitude_gain=float(np.hypot(c,d)/amp) if amp>1e-6 else None,
                phase_delay_ms=-1000*phase/(2*np.pi*f) if phase is not None else None))
        result['frequency_response']=spectrum
    omega=np.asarray(data['imu_omega']);result['gyro_rms_rad_s']=float(np.sqrt(np.mean(np.sum(omega**2,axis=1))))
    result['gyro_peak_rad_s']=float(np.linalg.norm(omega,axis=1).max())
    if 'imu_acceleration_raw' in data:
        a=np.asarray(data['imu_acceleration_raw']);a=a-a.mean(axis=0)
        result['imu_demeaned_acceleration_rms']=float(np.sqrt(np.mean(np.sum(a*a,axis=1))))
    return result


def compare(baseline,paired,output):
    baseline=Path(baseline);paired=Path(paired);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    bs=json.loads((baseline/'sequence.json').read_text());ps=json.loads((paired/'sequence.json').read_text())
    if bs['joint']!='L1' or ps['format']!=PROFILE:raise ValueError('Expected baseline L1 and paired L1/R1 sequence')
    paired_records=completed_records(paired,synthetic=ps['synthetic'])
    from matplotlib import pyplot as plt
    rows=[];problems=[]
    for step in load_plan('L1R1')[1]:
        name=step['name'];wave=step['wave']
        try:
            if name not in paired_records:raise ValueError('Missing complete paired subrecord')
            paired_folder=Path(paired_records[name]['directory'])
            bm=json.loads((baseline/name/'manifest.json').read_text());pm=json.loads((paired_folder/'manifest.json').read_text())
            if bm['chirp']!=pm['chirp'] or pm['chirp']!=json.loads(json.dumps(asdict(wave))):raise ValueError('Waveform mismatch')
            for field in ('stiffness','damping','effort','joint_names','encoder_bias'):
                if bm['contract'][field]!=pm['contract'][field]:raise ValueError('Hardware contract differs: '+field)
            b=convert(baseline/name,allow_base_motion=True);p=convert(paired_folder,allow_base_motion=True)
            if b['source']!=p['source']:raise ValueError('Cannot mix synthetic and real records')
            if p['active_joints']!=['L1','R1'] or 'support_pose_override' in p:raise ValueError('Unexpected paired fixture')
            row=dict(name=name,group=step['group'],role=step['role'],baseline_L1=response(b,'L1',wave),
                suspended_L1=response(p,'L1',wave),suspended_R1=response(p,'R1',wave),
                real_sum_position_rmse_rad=float(np.sqrt(np.mean((p['dof_pos'][:,0]+p['dof_pos'][:,6]+.2)**2))),
                real_sum_velocity_rms_rad_s=float(np.sqrt(np.mean((p['dof_vel'][:,0]+p['dof_vel'][:,6])**2))),
                baseline_quality=b['quality'],paired_quality=p['quality'],
                raw_sha256=dict(baseline=b['quality']['raw_sha256'],paired=p['quality']['raw_sha256']))
            fig,axs=plt.subplots(4,1,figsize=(11,11),sharex=True)
            for d,label,color in [(b,'Table L1','tab:blue'),(p,'Suspended L1','tab:orange')]:
                axs[0].plot(d['time'],d['des_dof_pos'][:,0],color=color,ls='--',lw=.7,label=label+' target')
                axs[0].plot(d['time'],d['dof_pos'][:,0],color=color,lw=.9,label=label+' measured')
                axs[1].plot(d['time'],d['dof_pos'][:,0]-d['des_dof_pos'][:,0],color=color,lw=.8,label=label)
                axs[3].plot(d['time'],np.linalg.norm(d['imu_omega'],axis=1),color=color,lw=.8,label=label)
            axs[2].plot(p['time'],p['des_dof_pos'][:,6],ls='--',lw=.8,label='R1 target')
            axs[2].plot(p['time'],p['dof_pos'][:,6],lw=.8,label='R1 measured')
            for ax,label in zip(axs,['L1 angle (rad)','L1 error (rad)','R1 angle (rad)','Body gyro (rad/s)']):
                ax.set_ylabel(label);ax.grid(alpha=.25);ax.legend(loc='upper right',fontsize=8)
            axs[-1].set_xlabel('Seconds from excitation start; no lag alignment')
            fig.suptitle(name+' | Table pressed single vs suspended opposed pair')
            fig.tight_layout();fig.savefig(output/(name+'.png'),dpi=150);plt.close(fig);rows.append(row)
        except (ValueError,KeyError,OSError) as e:problems.append(dict(name=name,error=str(e)))
    summary=dict(records=rows,problems=problems,matched_records=len(rows),complete=len(rows)==17 and not problems,
        baseline=str(baseline),paired=str(paired),
        conditions={'baseline':'Operator reports table support and hand pressure; L1 moves, R2 -90 degrees',
                    'paired':'Suspended, operator steadies waist; L1/R1 opposed, both joint 2 at zero'},
        limitations=['Fixture, opposite-leg posture and excitation count change together; no isolated causal conclusion.',
                     'Equivalent phase delay is frequency-dependent closed-loop response, not identified command transport delay.',
                     'Amplitude of applied hand force is not measured.','Opposed measured velocity is a proxy, not a measurement of momentum or force.'])
    (output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    fields=['record','group','table_L1_rmse_rad','suspended_L1_rmse_rad','suspended_R1_rmse_rad','table_gyro_rms','suspended_gyro_rms']
    with (output/'comparison.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(fields)
        for r in rows:writer.writerow([r['name'],r['group'],r['baseline_L1']['tracking_rmse_rad'],r['suspended_L1']['tracking_rmse_rad'],r['suspended_R1']['tracking_rmse_rad'],r['baseline_L1']['gyro_rms_rad_s'],r['suspended_L1']['gyro_rms_rad_s']])
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--paired',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    r=compare(a.baseline,a.paired,a.output);print(json.dumps(dict(matched_records=r['matched_records'],problems=r['problems'])))
    if not r['complete']:raise SystemExit(2)
