"""Diagnostic plant swaps under the same recorded commands; no parameter promotion."""
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
from compare_real_walk import ROOT,NAMES,load_csv,make_replay,initialize,sample_state
from compare_support_trials import settled_zero
from command_delay import JointCommandDelay

VARIANTS={
    'pace_implicit':{},
    'pace_implicit_plus_10ms':{'extra_delay':2},
    'pace_implicit_plus_20ms':{'extra_delay':4},
    'pace_contact_mu_0p3':{'mu':.3},
    'pace_contact_mu_1p3':{'mu':1.3},
    'nominal_implicit':{'nominal':True},
    'nominal_explicit_ideal_15ms':{'nominal':True,'explicit':True,'delay':3},
    'nominal_explicit_dc_5ms':{'nominal':True,'explicit':True,'dc':True,'delay':1},
    'nominal_explicit_dc_15ms':{'nominal':True,'explicit':True,'dc':True,'delay':3},
    'nominal_explicit_dc_25ms':{'nominal':True,'explicit':True,'dc':True,'delay':5},
}


def make(spec):
    r=make_replay(ROOT/'deploy/policies/w1196_walk_v4_17000','original' if spec.get('nominal') else 'pace')
    if 'delay' in spec:r.command_delay=JointCommandDelay([spec['delay']]*12)
    if 'extra_delay' in spec:r.command_delay=JointCommandDelay(r.command_delay.delays+spec['extra_delay'])
    if 'mu' in spec:r.model.geom_friction[:,0]=spec['mu']
    if spec.get('explicit'):
        r.model.actuator_gainprm[r.motors]=0.;r.model.actuator_gainprm[r.motors,0]=1.
        r.model.actuator_biasprm[r.motors]=0.
    return r


def run(r,spec,d,start,duration,closed=False):
    _,order=initialize(r,d,start)
    states=[];times=[];fall=None;clip_count=0
    for k in range(round(duration/.005)+1):
        t=start+k*.005;ix=np.clip(np.searchsorted(d['time'],t,side='right')-1,0,len(d['time'])-1)
        if closed:
            if k%r.policy.decimation==0:
                r.command[:]=d['command'][ix]
                phase=np.arctan2(d['obs'][ix,-2],d['obs'][ix,-1])%(2*np.pi)
                r.policy.policy_step=round(phase*r.policy.gait_period/(2*np.pi*r.policy.step_dt))
                r.target=r.policy._target_from_action(r.policy._infer(r.observe()))
        else:r.target=d['target'][ix,order].astype(np.float32)
        states.append(sample_state(r));times.append(t)
        if r.data.xpos[r.base,2]<.2 or np.arccos(np.clip(-states[-1][33],-1,1))>.8:
            fall=t
            if closed:break
        if k==round(duration/.005):break
        target=r.command_delay.compute(r.target)
        if spec.get('explicit'):
            velocity=r.data.qvel[r.dofs];u=r.kp*(target-r.data.qpos[r.qpos])-r.kd*velocity
            lo=-r.effort.copy();hi=r.effort.copy()
            if spec.get('dc'):
                # Current colleague W1196: J1..J5 DC, J6 delayed IdealPD.
                use=np.array([not n.endswith('6') for n in r.policy.real_joint_names])
                v=np.clip(velocity[use],-2*r.speed[use],2*r.speed[use])
                hi[use]=np.minimum(r.effort[use],r.effort[use]*(1-v/r.speed[use]))
                lo[use]=np.maximum(-r.effort[use],r.effort[use]*(-1-v/r.speed[use]))
            clip_count+=int(np.sum((u<lo)|(u>hi)))
            r.data.ctrl[r.motors]=np.clip(u,lo,hi)
        else:r.data.ctrl[r.motors]=target
        mujoco.mj_step(r.model,r.data);mujoco.mj_forward(r.model,r.data)
        if not np.isfinite(r.data.qpos).all():raise ValueError('Nonfinite diagnostic rollout')
    return np.asarray(times),np.asarray(states),fall,clip_count


def main():
    torch.set_num_threads(1)
    out=ROOT/'reports/w1196_pace_audit_20261106'
    files=sorted((ROOT/'data/w1196_walk/20261106_v4_17000_hand_pressure/policy_csv').glob('*.csv'))
    result=dict(method='Same recorded target short predictions, normal trials 1 and 3 only; V4 actor retained for closed-loop sensitivity.',
        limitations=['MuJoCo diagnostics, not PhysX equivalence or a DC model refit.',
            'Measured root translation/linear velocity/contact force unavailable; root velocity starts zero.',
            'Model swaps are not new policies; failures do not judge policies trained with those models.',
            'Explicit PD updated at 200 Hz; numerical integration differs from implicit drives.',
            'Changing friction on both ground and feet is a uniform coefficient sensitivity; no physical friction calibration.'],variants={})
    for name,spec in VARIANTS.items():
        r=make(spec);errors={str(h):[] for h in [.05,.1,.2]};closed=[]
        for fi in [0,2]:
            d=load_csv(files[fi]);mask=settled_zero(d);t=d['time']
            for start in np.arange(2.,t[-1]-.3,1.):
                m=(t>=start)&(t<=start+.2)
                if not m.any() or not mask[m].all():continue
                st,state,_,_=run(r,spec,d,float(start),.2)
                for horizon in [.05,.1,.2]:
                    k=round(horizon/.005);real=np.array([np.interp(st[k],t,d['q'][:,j]) for j in range(12)])
                    errors[str(horizon)].append(state[k,:12]-real)
            # Begin after startup at measured state, with logged observation history.
            st,state,fall,nclip=run(r,spec,d,2.,10.,closed=True)
            closed.append(dict(trial=fi+1,duration_s=float(st[-1]-st[0]),fall_time=fall,
                gyro_vector_rms=float(np.sqrt(np.mean(np.sum(state[:,28:31]**2,axis=1)))),
                explicit_clip_count=nclip))
        summary={}
        for h,e in errors.items():
            e=np.asarray(e);summary[h]=dict(windows=len(e),all_joint_rmse_deg=float(np.degrees(np.sqrt(np.mean(e**2)))),
                joint_rmse_deg=np.degrees(np.sqrt(np.mean(e**2,axis=0))).tolist())
        result['variants'][name]=dict(spec=spec,short_predictions=summary,closed_loop=closed)
        (out/'actuator_model_sensitivity.json').write_text(json.dumps(result,indent=2)+'\n')
        print(name,summary['0.1']['all_joint_rmse_deg'],closed,flush=True)


if __name__=='__main__':main()
