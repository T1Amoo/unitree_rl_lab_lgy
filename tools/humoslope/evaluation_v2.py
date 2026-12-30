"""Held-out V2 gait admission: first episodes, finite metrics, all directions."""
import math
import numpy as np


def cells():
    flat=[('stand',(0,0,0)),('forward03',(.3,0,0)),('forward05',(.5,0,0)),
          ('backward',(-.3,0,0)),('left',(0,.3,0)),('right',(0,-.3,0)),
          ('turn_left',(0,0,1.)),('turn_right',(0,0,-1.))]
    result=[dict(name=n,grade=0,profile='ridge',command=list(cmd),speed=.3,
                 min_success=.9,max_velocity_rmse=.12,max_yaw_rmse=.25,
                 max_tilt_rms_deg=8.,max_tilt_p95_deg=15.,
                 min_clearance_m=.03 if cmd[0]>0 else None) for n,cmd in flat]
    for grade,success,error in [(5,.85,.16),(10,.75,.20),(15,.6,.24)]:
        for profile in ['ridge','trough']:
            result.append(dict(name=f'{profile}_{grade}',grade=grade,profile=profile,
                command=[.3,0,0],speed=.3,min_success=success,max_velocity_rmse=error,max_yaw_rmse=.3))
    return result


def cell_pass(report,cell):
    if (report.get('schema')!='humoslope_v2_evaluation' or report.get('num_trials')!=32
            or len(report.get('trials',[]))!=32 or report.get('command')!=cell['command']
            or report.get('grade_deg')!=cell['grade'] or report.get('profile')!=cell['profile']
            or report.get('friction')!=.6): return False
    required=['cycle_velocity_rmse_mps','cycle_yaw_rmse_rps','tilt_rms_deg','tilt_p95_deg',
              'mean_clearance_cycle_peak_m','contact_slip_mps','joint_rmse_deg']
    for trial in report['trials']:
        if any(not math.isfinite(trial.get(k,float('nan'))) for k in required): return False
        if trial.get('success') and trial.get('cycles',0)<5: return False
        clearance=trial.get('clearance_cycle_peak_LR_m',[])
        if len(clearance)!=2 or not all(math.isfinite(v) for v in clearance): return False
    # Per-trial quality fraction, not a pooled mean hiding one-sided failures.
    def qualifies(t):
        if not t['success'] or t['cycle_velocity_rmse_mps']>cell['max_velocity_rmse'] or t['cycle_yaw_rmse_rps']>cell['max_yaw_rmse']: return False
        if cell['grade']==0:
            if t['tilt_rms_deg']>cell['max_tilt_rms_deg'] or t['tilt_p95_deg']>cell['max_tilt_p95_deg']: return False
            if cell['min_clearance_m'] is not None and min(t['clearance_cycle_peak_LR_m'])<cell['min_clearance_m']: return False
        return True
    return sum(qualifies(t) for t in report['trials'])/32 >= cell['min_success']


def evaluate(wrapped,runner,a,save):
    import torch
    from isaaclab.utils.math import quat_apply_inverse,yaw_quat
    from unitree_rl_lab.tasks.locomotion.robots.w1196_humoslope import mdp
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196_FOOT_HEIGHT_OFFSET
    env=wrapped.unwrapped;obs=wrapped.get_observations();n=env.num_envs
    command=np.array(a.eval_command if a.eval_command is not None else [a.eval_speed,0,0])
    horizon=20. if a.eval_grade==0 else 40.
    steps=round(horizon/env.step_dt);finished=torch.zeros(n,dtype=torch.bool,device=env.device)
    start=env.scene['robot'].data.root_pos_w[:,0].clone();records=[];end_step=[steps]*n;success=[False]*n
    for step in range(steps):
        with torch.inference_mode(): action=runner.alg.policy.act_inference(obs)
        obs,_,done,_=wrapped.step(action);s=mdp.state(env);r=s.robot
        pos=torch.where(done.bool(),env._hs_terminal_position[:,0],r.data.root_pos_w[:,0])
        vel=quat_apply_inverse(yaw_quat(r.data.root_quat_w),r.data.root_lin_vel_w)
        tilt=torch.acos((-r.data.projected_gravity_b[:,2]).clamp(-1,1))
        feet=r.data.body_pos_w[:,env._hs_ids[0]];hits=env.scene['height_scanner'].data.ray_hits_w
        good=torch.isfinite(hits).all(-1)
        dist=(feet[:,:,None,:2]-torch.nan_to_num(hits[:,None,:,:2])).norm(dim=-1).masked_fill(~good[:,None],float('inf'))
        floor=hits[:,:,2].gather(1,dist.argmin(-1))
        clearance=feet[:,:,2]-W1196_FOOT_HEIGHT_OFFSET-floor
        contact=s.magnitude>5
        slip=r.data.body_lin_vel_w[:,env._hs_ids[0],:2].norm(dim=-1)*contact
        qerr=(r.data.joint_pos-r.data.joint_pos_target).square().mean(-1)
        g=r.data.projected_gravity_b
        pitch=torch.asin(g[:,0].clamp(-1,1))
        roll=torch.atan2(-g[:,1],-g[:,2])
        posture=torch.stack((pitch,roll,r.data.root_ang_vel_b[:,0],r.data.root_ang_vel_b[:,1]),-1)
        # [vx,vy,wz,tilt,clearR,clearL,slipR,slipL,contactR,contactL,qerror,pitch,roll,wx,wy,valid]
        values=torch.cat((vel[:,:2],r.data.root_ang_vel_w[:,2:3],tilt[:,None],clearance,
            slip,contact,qerr[:,None],posture,((~finished)&(~done.bool()))[:,None]),-1)
        records.append(values.cpu().numpy())
        reached=(pos-start>=5.25) if a.eval_grade>0 else torch.zeros_like(finished)
        end=(done.bool()|reached)&~finished
        if step==steps-1: end |= ~finished
        for i in torch.nonzero(end).flatten().tolist():
            end_step[i]=step+1
            success[i]=bool(reached[i]) if a.eval_grade>0 else bool(not env.termination_manager.terminated[i] and step>=steps-2)
        finished |= end
        if finished.all():break
    data=np.asarray(records);trials=[];cycle=round(.6/env.step_dt)
    for i in range(n):
        x=data[:end_step[i],i];valid=x[:,-1]>.5;valid[:round(2./env.step_dt)]=False
        groups=[];peaks=[]
        for j in range(0,len(x)-cycle+1,cycle):
            if valid[j:j+cycle].all():
                groups.append(x[j:j+cycle,:3].mean(0)-command)
                peaks.append(x[j:j+cycle,4:6].max(0))
        errors=np.asarray(groups) if groups else np.full((1,3),np.nan)
        clear=np.asarray(peaks).mean(0)[::-1] if peaks else np.full(2,np.nan)
        v=x[valid];tilt=v[:,3]*180/math.pi
        trials.append(dict(env_id=i,success=success[i],cycles=len(groups),elapsed_s=end_step[i]*env.step_dt,
            instant_yaw_tracking_rmse_rps=float(np.sqrt(((v[:,2]-command[2])**2).mean())) if len(v) else float('nan'),
            heading_error_range_deg=float(np.ptp(np.quantile(np.cumsum(v[:,2]-command[2])*env.step_dt,[.05,.95]))*180/math.pi) if len(v) else float('nan'),
            cycle_velocity_rmse_mps=float(np.sqrt((errors[:,:2]**2).sum(-1).mean())),
            cycle_yaw_rmse_rps=float(np.sqrt((errors[:,2]**2).mean())),
            tilt_rms_deg=float(np.sqrt((tilt**2).mean())) if len(v) else float('nan'),
            tilt_p95_deg=float(np.quantile(tilt,.95)) if len(v) else float('nan'),
            clearance_cycle_peak_LR_m=clear.tolist(),mean_clearance_cycle_peak_m=float(clear.mean()),
            contact_slip_mps=float(v[:,6:8].sum()/max(v[:,8:10].sum(),1)) if len(v) else float('nan'),
            joint_rmse_deg=float(np.sqrt(v[:,10].mean())*180/math.pi) if len(v) else float('nan'),
            mean_vx_mps=float(v[:,0].mean()) if len(v) else float('nan'),
            pitch_mean_deg=float(v[:,11].mean()*180/math.pi) if len(v) else float('nan'),
            pitch_std_deg=float(v[:,11].std()*180/math.pi) if len(v) else float('nan'),
            roll_mean_deg=float(v[:,12].mean()*180/math.pi) if len(v) else float('nan'),
            roll_std_deg=float(v[:,12].std()*180/math.pi) if len(v) else float('nan'),
            tilt_omega_rms_rps=float(np.sqrt((v[:,13:15]**2).sum(-1).mean())) if len(v) else float('nan')))
    report=dict(schema='humoslope_v2_evaluation',num_trials=n,trials=trials,command=command.tolist(),
        grade_deg=a.eval_grade,profile=a.eval_profile,friction=a.eval_friction,seed=a.seed,
        success_rate=sum(success)/n,
        metric_note='First episode only; 2 s settling excluded; RMSE of complete 0.6 s cycle mean heading velocities; no hardware acceptance')
    for field in ['instant_yaw_tracking_rmse_rps','heading_error_range_deg','cycle_velocity_rmse_mps','cycle_yaw_rmse_rps','tilt_rms_deg','mean_clearance_cycle_peak_m','contact_slip_mps','joint_rmse_deg','mean_vx_mps','pitch_mean_deg','pitch_std_deg','roll_mean_deg','roll_std_deg','tilt_omega_rms_rps']:
        report[field]=float(np.mean([t[field] for t in trials]))
    save('evaluation.json',report)
