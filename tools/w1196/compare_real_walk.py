"""Audit a walking CSV and replay its targets/commands in MuJoCo, without hardware I/O."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import mujoco
from sim2sim import Replay, ROOT
from command_delay import JointCommandDelay
from rl_real_py.policy_runtime import TermGroupedHistory, gravity_from_quat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=[f'{s}{i}' for s in 'LR' for i in range(1,7)]


def columns(a,prefix,n=12):
    return np.column_stack([a[f'{prefix}{i}'] for i in range(n)])


def load_csv(path):
    a=np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf-8')
    if a.ndim!=1 or len(a)<30 or np.any(np.diff(a['t'])<=0):raise ValueError('Need at least 30 monotonic policy rows')
    data=dict(time=a['t'],q=columns(a,'q'),dq=columns(a,'qd'),target=columns(a,'pub'),
        policy_target=columns(a,'cmd'),actions=columns(a,'act'),obs=columns(a,'obs',47),
        omega=np.column_stack([a[k] for k in ['wx','wy','wz']]),
        quaternion=np.column_stack([a[k] for k in ['qw','qx','qy','qz']]),
        gravity=np.column_stack([a[k] for k in ['gx','gy','gz']]),
        command=np.column_stack([a[k] for k in ['cmd_vx','cmd_vy','cmd_yaw']]),
        effort_protocol_units=columns(a,'tau'),policy_ms=a['policy_ms'])
    if any(not np.isfinite(v).all() for v in data.values()):raise ValueError('Nonfinite recording')
    data['quaternion']/=np.linalg.norm(data['quaternion'],axis=1)[:,None]
    return data


def roll_pitch(gravity):
    g=np.asarray(gravity)
    return np.column_stack((np.arctan2(-g[:,1],-g[:,2]),np.arcsin(np.clip(g[:,0],-1,1))))


def metrics(data,lo,hi):
    mask=(data['time']>=lo)&(data['time']<hi)
    if mask.sum()<3:return None
    error=data['q'][mask]-data['target'][mask];rp=roll_pitch(data['gravity'][mask])
    return dict(start=float(lo),end=float(hi),samples=int(mask.sum()),
        command_mean=data['command'][mask].mean(0).tolist(),command_range=np.ptp(data['command'][mask],axis=0).tolist(),
        omega_rms_rad_s=np.sqrt(np.mean(data['omega'][mask]**2,axis=0)).tolist(),
        omega_vector_rms_rad_s=float(np.sqrt(np.mean(np.sum(data['omega'][mask]**2,axis=1)))),
        roll_pitch_mean_deg=np.degrees(rp.mean(0)).tolist(),roll_pitch_std_deg=np.degrees(rp.std(0)).tolist(),
        tracking_rmse_deg=np.degrees(np.sqrt(np.mean(error**2,axis=0))).tolist(),
        tracking_all_joint_rmse_deg=float(np.degrees(np.sqrt(np.mean(error**2)))),
        command_amplitude_p01_p99_deg=np.degrees(np.diff(np.quantile(data['target'][mask],[.01,.99],axis=0),axis=0)[0]/2).tolist(),
        actual_amplitude_p01_p99_deg=np.degrees(np.diff(np.quantile(data['q'][mask],[.01,.99],axis=0),axis=0)[0]/2).tolist(),
        mean_effort_protocol_units=data['effort_protocol_units'][mask].mean(0).tolist())


def audit_policy(data,run):
    r=Replay(run);p=r.policy
    history=TermGroupedHistory(p.term_dims,p.history_lengths)
    splits=np.cumsum(p.term_dims)[:-1]
    x=np.stack([history.update(np.split(row.astype(np.float32),splits)) for row in data['obs']])
    with torch.inference_mode():
        raw=np.concatenate([p._net(torch.from_numpy(x[i:i+256])).numpy() for i in range(0,len(x),256)])
    action=np.clip(raw,-p.action_clip,p.action_clip)
    # CSV stores clipped actions and six-decimal observations, not raw network output.
    warmup=max(p.history_lengths)
    error=action[warmup:]-data['actions'][warmup:]
    targets=np.stack([p._target_from_action(row) for row in data['actions'].astype(np.float32)])
    order=[p.real_joint_names.index(n) for n in NAMES]
    target_error=targets[:,order]-data['policy_target']
    return dict(history_warmup_rows_excluded=warmup,action_max_abs_error=float(np.abs(error).max()),
        action_rmse=float(np.sqrt(np.mean(error**2))),
        action_to_logged_target_max_error_rad=float(np.abs(target_error).max()),
        matches_with_csv_rounding=bool(np.abs(error).max()<2e-5 and np.abs(target_error).max()<2e-6))


def make_replay(run,variant):
    r=Replay(run)
    if variant=='original':
        ankle=np.array([n.endswith('6') for n in r.dep['joint_names']])
        r.model.dof_armature[r.dofs]=np.where(ankle,.00219,.0509)
        r.model.dof_damping[r.dofs]=np.where(ankle,.54,0.)
        r.model.dof_frictionloss[r.dofs]=np.where(ankle,0.,.5)
        r.command_delay=JointCommandDelay([0]*12)
    return r


def initialize(r,data,start):
    r.reset();idx=int(np.searchsorted(data['time'],start,side='right')-1);idx=max(0,idx)
    to_model=[NAMES.index(n) for n in r.policy.real_joint_names]
    r.data.qpos[r.qpos]=data['q'][idx,to_model]
    r.data.qvel[r.dofs]=data['dq'][idx,to_model]
    base=r.base_qpos
    r.data.qpos[base:base+3]=[0.,0.,.6]
    r.data.qpos[base+3:base+7]=data['quaternion'][idx]
    # Free-joint angular velocity uses the body frame; linear velocity is unmeasured.
    r.data.qvel[:3]=0.;r.data.qvel[3:6]=data['omega'][idx]
    mujoco.mj_forward(r.model,r.data)
    soles=[r.model.geom(f'{side}_sole_{i}').id for side in ['left','right'] for i in range(1,7)]
    bottom=min(r.data.geom_xpos[g,2]-abs(r.data.geom_xmat[g].reshape(3,3)[2,2])*r.model.geom_size[g,1]-r.model.geom_size[g,0] for g in soles)
    r.data.qpos[base+2]-=bottom-.0005
    mujoco.mj_forward(r.model,r.data)
    r.target=data['target'][idx,to_model].astype(np.float32)
    r.command_delay.reset(r.target)
    # Seed delays from recorded commands before the selected start, not a fresh zero target.
    for step in range(int(r.command_delay.delays.max()),0,-1):
        old=max(0,int(np.searchsorted(data['time'],start-step*.005,side='right')-1))
        r.command_delay.compute(data['target'][old,to_model])
    p=r.policy; splits=np.cumsum(p.term_dims)[:-1]
    for row in data['obs'][max(0,idx-15):idx]:p.hist.update(np.split(row.astype(np.float32),splits))
    if idx:p.last_action=data['actions'][idx-1].astype(np.float32)
    return idx,to_model


def sample_state(r):
    order=[r.policy.real_joint_names.index(n) for n in NAMES]
    omega=np.zeros(6)
    mujoco.mj_objectVelocity(r.model,r.data,mujoco.mjtObj.mjOBJ_XBODY,r.base,omega,1)
    quat=r.data.xquat[r.base].copy()
    return np.r_[r.data.qpos[r.qpos][order],r.data.qvel[r.dofs][order],quat,omega[:3],
        gravity_from_quat(quat),r.data.xpos[r.base],r.target[order]]


def rollout(r,data,start,duration,mode,stop_on_fall=True):
    idx,order=initialize(r,data,start);initial=r.target.copy();samples=[];times=[];fall=None
    count=int(np.floor(duration/r.model.opt.timestep))+1
    for k in range(count):
        t=start+k*r.model.opt.timestep
        idx=max(0,min(len(data['time'])-1,int(np.searchsorted(data['time'],t,side='right')-1)))
        if mode=='targets':r.target=data['target'][idx,order].astype(np.float32)
        elif k%r.policy.decimation==0:
            r.command[:]=data['command'][idx]
            # Match the logged gait-clock schedule, including its startup hold.
            phase=np.arctan2(data['obs'][idx,-2],data['obs'][idx,-1])%(2*np.pi)
            r.policy.policy_step=int(round(phase*r.policy.gait_period/(2*np.pi*r.policy.step_dt)))
            r.target=r.policy._target_from_action(r.policy._infer(r.observe()))
            if start==data['time'][0] and t-start<.2:
                a=np.clip((t-start)/.2,0,1);s=a*a*(3-2*a);r.target=(1-s)*initial+s*r.target
        samples.append(sample_state(r));times.append(t)
        tilt=np.arccos(np.clip(-samples[-1][33],-1,1))
        if r.data.xpos[r.base,2]<.2 or tilt>.8:
            fall=t
            if stop_on_fall:break
        if k==count-1:break
        r.apply_target()
        mujoco.mj_step(r.model,r.data);mujoco.mj_forward(r.model,r.data)
        if not np.isfinite(r.data.qpos).all():raise RuntimeError('Nonfinite replay')
    return np.asarray(times),np.asarray(samples),fall


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--duration',type=float,default=20.)
    a=p.parse_args();torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False)
    d=load_csv(a.csv);t=d['time'];windows=[metrics(d,x,min(x+5,t[-1]+.001)) for x in np.arange(t[0],t[-1]-1,5)]
    result=dict(csv=str(a.csv.resolve()),csv_sha256=hashlib.sha256(a.csv.read_bytes()).hexdigest(),joint_names=NAMES,
        duration_s=float(t[-1]-t[0]),rows=len(t),policy_interval_ms=np.percentile(np.diff(t)*1000,[0,50,95,99,100]).tolist(),
        policy_audit=audit_policy(d,a.run),windows_5s=windows,
        assumptions=['Flat ground with the existing W1196 MuJoCo contact model.',
            'Measured joint state, orientation and angular velocity initialize each replay.',
            'Base height inferred from the lowest sole; base linear velocity is unmeasured and initialized to zero.',
            'No hand force is imposed. Commanded velocities are not measured robot velocities.',
            'CSV has 50 Hz state/target samples; commands use zero-order hold without cross-correlation alignment.',
            'Motor effort is uncalibrated protocol telemetry, not joint torque in Nm.',
            'Short target replays test coupled dynamics including contact; they do not isolate bare-motor parameters.'])
    for variant in ['pace','original']:
        r=make_replay(a.run,variant)
        for mode in ['targets','closed_loop']:
            duration=min(a.duration,t[-1]-t[0])
            st,states,fall=rollout(r,d,t[0],duration,mode)
            np.savez_compressed(a.output/f'{variant}_{mode}.npz',time=st,states=states)
            result[f'{variant}_{mode}']=dict(simulated_s=float(st[-1]-st[0]),fall_time_csv=fall,
                omega_rms_rad_s=np.sqrt(np.mean(states[:,28:31]**2,axis=0)).tolist(),
                tracking_rmse_deg=np.degrees(np.sqrt(np.mean((states[:,:12]-states[:,37:49])**2,axis=0))).tolist())
        short=[]
        for start in np.arange(t[0]+1,t[-1]-.201,1.):
            st,states,_=rollout(r,d,float(start),.2,'targets',stop_on_fall=False)
            for horizon in [.05,.1,.2]:
                k=int(round(horizon/.005));truth=np.array([np.interp(st[k],t,d['q'][:,j]) for j in range(12)])
                short.append(dict(start=float(start),horizon=horizon,error_rad=(states[k,:12]-truth).tolist()))
        result[variant+'_short_replays']=short
        print(variant,result[variant+'_targets'],result[variant+'_closed_loop'],flush=True)
    (a.output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    rp=np.degrees(roll_pitch(d['gravity']))
    fig,axes=plt.subplots(4,1,figsize=(14,11),sharex=True,layout='constrained')
    for j,label in enumerate(['vx','vy','yaw']):axes[0].plot(t,d['command'][:,j],label=label)
    axes[0].set_ylabel('command [m/s, rad/s]')
    axes[1].plot(t,rp);axes[1].set_ylabel('roll/pitch [deg]')
    axes[2].plot(t,np.linalg.norm(d['omega'],axis=1),alpha=.5,label='gyro norm')
    axes[2].plot([w['start']+2.5 for w in windows],[w['omega_vector_rms_rad_s'] for w in windows],label='5s RMS')
    axes[2].set_ylabel('gyro [rad/s]')
    axes[3].plot(t,np.degrees(np.sqrt(np.mean((d['q']-d['target'])**2,axis=1))),alpha=.6)
    axes[3].set_ylabel('joint tracking RMS [deg]');axes[3].set_xlabel('CSV policy elapsed time [s]')
    for ax in axes:ax.grid(alpha=.25)
    axes[0].legend();axes[2].legend();fig.suptitle(a.csv.name+' | support phases require operator labels')
    fig.savefig(a.output/'real_overview.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(16,11),sharex=True,layout='constrained')
    mask=t<=t[0]+a.duration
    for j,ax in enumerate(axes.flat):
        ax.plot(t[mask],np.degrees(d['target'][mask,j]),'--',color='gray',label='published target')
        ax.plot(t[mask],np.degrees(d['q'][mask,j]),label='real')
        for variant in ['pace','original']:
            sim=np.load(a.output/f'{variant}_targets.npz')
            ax.plot(sim['time'],np.degrees(sim['states'][:,j]),label='MuJoCo '+variant,alpha=.8)
        ax.set_title(NAMES[j]);ax.grid(alpha=.25);ax.set_ylabel('angle [deg]')
    axes[0,0].legend();fig.suptitle('Same published targets; free base; simulation curves end at fall')
    fig.savefig(a.output/'target_replay.png',dpi=150);plt.close(fig)
    print('OUTPUT',a.output,flush=True)


if __name__=='__main__':main()
