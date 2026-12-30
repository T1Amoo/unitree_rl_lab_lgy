"""Paired held-out tests for sustained-force standing and walking, flat MuJoCo."""
import math
import mujoco
import numpy as np

from sim2sim import Replay


def landed_steps(load, position, direction, tilt, start, end, weight):
    """Count actual swing and directional replacement of a sole before excessive tilt."""
    result=[]
    for side in range(2):
        i=start
        while i<end:
            if tilt[i]>20:
                break
            swing=(load[i,side]<.08*weight and load[i,1-side]>.45*weight)
            if not swing:
                i+=1
                continue
            first=i
            while i<end and load[i,side]<.08*weight and tilt[i]<=20:
                i+=1
            if i-first<2 or i>=end or tilt[i]>20:
                continue
            j=i
            while j+2<end and j-first<=30 and tilt[j]<=20:
                if np.any(tilt[i:j+3]>20):
                    break
                if np.all(load[j:j+3,side]>.20*weight):
                    offset=position[j+2,side]-position[first-1,side]
                    if np.dot(offset,direction)>=.03 and np.dot(position[j+2,side]-position[start-1,side],direction)>=.03:
                        result.append((int(j+2),side))
                    break
                j+=1
    return sorted(result)


def trial(package, command, direction, fraction, duration, seed, *, kick_mps=0., replay=None,
          anchor_displacement_m=0., recovery_window_s=0.):
    sim=Replay(package) if replay is None else replay
    if replay is not None:
        sim.command[:] = 0.
        sim.reset()
    dt=sim.policy.step_dt
    rng=np.random.default_rng(seed)
    sim.data.qpos[sim.qpos]+=rng.uniform(-.006,.006,len(sim.qpos))
    mujoco.mj_forward(sim.model,sim.data)
    t0=round((3.6+rng.uniform(-.15,.15))/dt)
    end=t0+round(duration/dt)
    length=end+round(3./dt)
    angle=math.radians(direction)+rng.uniform(-.05,.05)
    unit=np.array([math.cos(angle),math.sin(angle)])
    weight=sim.model.body_mass.sum()*abs(sim.model.opt.gravity[2])
    feet,spacing=[],[]
    sides=[sim.model.body('Link_'+side+'6').id for side in ('R','L')]
    anchor_metrics = {}
    if anchor_displacement_m:
        if any(command) or duration <= 0 or fraction <= 0:
            raise ValueError("Anchor trial requires standing and a positive force cap and duration")
        mass = sim.model.body_mass.sum()
        anchor_origin = None
        previous_com = sim.data.xipos[sim.base, :2].copy()
        max_force = max_travel = 0.
    for i in range(length):
        sim.command[:]=command if i>=round(.8/dt) else [0.,0.,0.]
        sim.data.xfrc_applied[sim.base,:2]=(fraction*weight*unit if t0<=i<end else 0.)
        if anchor_displacement_m:
            # Move the spring attachment, let contacts determine the actual response.
            com = sim.data.xipos[sim.base, :2].copy()
            velocity = (com - previous_com) / dt
            if i == t0:
                anchor_origin = com.copy()
            if t0 <= i < end:
                ramp = min(1., (i-t0)*dt / (.30*duration))
                target = anchor_origin + unit * (ramp * anchor_displacement_m)
                force = mass * (55.*(target-com) - 3.*velocity)
                norm = float(np.linalg.norm(force))
                cap = weight*fraction
                sim.data.xfrc_applied[sim.base,:2] = force * min(1.,cap/max(norm,1.e-12))
                max_force = max(max_force, min(cap,norm))
                max_travel = max(max_travel, float((com-anchor_origin) @ unit))
            previous_com = com
        if kick_mps and i == t0:
            # The single free joint stores world-frame linear velocity in its first three DOFs.
            root = sim.model.body_jntadr[sim.base]
            assert sim.model.jnt_type[root] == mujoco.mjtJoint.mjJNT_FREE
            adr = sim.model.jnt_dofadr[root]
            sim.data.qvel[adr:adr+2] += kick_mps * unit
            mujoco.mj_forward(sim.model, sim.data)
        sim.step()
        centers=sim.data.xpos[sides]+sim.data.xmat[sides].reshape(2,3,3) @ np.array([.0565,0.,-.015])
        feet.append(centers[:,:2])
        sep=sim.data.xpos[sides[1],:2]-sim.data.xpos[sides[0],:2]
        head=sim.data.xmat[sim.base].reshape(3,3)[:2,0]
        head=head/max(np.linalg.norm(head),1.e-6)
        spacing.append((sep @ head,sep @ np.array([-head[1],head[0]])))
        if sim.fallen:
            break
    a=np.asarray(sim.rows)
    # Replay.feet order can differ from actuator order. Map loads to physical R,L.
    load=a[:,-4:-2][:,[list(sim.feet).index(side) for side in sides]]
    tilt=np.degrees(a[:,10])
    reached=len(a)==length and not sim.fallen
    if anchor_displacement_m:
        anchor_metrics = dict(anchor_displacement_m=anchor_displacement_m, peak_applied_force_N=max_force,
                              max_base_COM_displacement_along_pull_m=max_travel)
    row=dict(seed=seed,command=list(command),direction_deg=direction,fraction=fraction,
             duration_s=duration,fell=bool(sim.fallen), **anchor_metrics)
    if any(command):
        if reached:
            vel=a[-50:,4:7]
            err=np.sqrt(np.mean((vel-command)**2,axis=0))
            row.update(final_velocity=vel.mean(0).tolist(),tracking_rmse=err.tolist(),
                       final_tilt_rms_deg=float(np.mean(tilt[-50:]**2)**.5))
        return row
    feet=np.array(feet)
    initially_quiet=len(a)>=t0 and bool(np.all(tilt[t0-25:t0]<5) and np.all(np.linalg.norm(a[t0-25:t0,4:6],axis=1)<.10))
    steps=landed_steps(load,feet,unit,tilt,t0,min(len(a),end),weight)
    row.update(initially_quiet=initially_quiet,in_force_steps=len(steps),sides_landed=[x[1] for x in steps])
    form=np.asarray(spacing)
    if recovery_window_s > 0.:
        cutoff = min(len(a), end + round(recovery_window_s / dt))
        all_steps = landed_steps(load, feet, unit, tilt, t0, cutoff, weight)
        row['landings'] = [dict(foot=('R', 'L')[side], time_after_onset_s=round((i-t0)*dt, 4))
                           for i, side in all_steps]
        row['late_steps'] = sum(i >= end for i, _ in all_steps)
        row['final_ankle_width_range_m'] = (
            [float(form[-25:,1].min()), float(form[-25:,1].max())] if reached else None)
    post=a[-25:]
    pose=np.sqrt(np.mean((post[:,23:35]-sim.policy.default_real)**2,axis=1))
    pose_ok=np.degrees(pose)<6
    form_ok=(abs(form[-25:,0])<.04)&(abs(form[-25:,1]-.251803)<.035)
    two_feet=(load[-25:,:]>.15*weight).all(axis=1)
    quiet=(np.linalg.norm(post[:,4:6],axis=1)<.10)&(tilt[-25:]<5)
    stable_feet=np.max(np.linalg.norm(feet[-25:]-feet[-25],axis=2))<.015 if len(feet)>=25 else False
    settled=bool(initially_quiet and reached and stable_feet and (pose_ok & form_ok & two_feet & quiet).all())
    # In the clean/light controls, count unloads in any direction, including in-place tapping.
    window=load[t0:min(end+25,len(a))]
    tapped=any(np.any((window[:-1,side]<.08*weight)&(window[1:,side]<.08*weight)) for side in range(2))
    row.update(released_and_settled=settled,unloaded_either_foot=bool(tapped),
               step_and_final_stance=bool(steps and settled),
               final_pose_rmse_deg=float(np.degrees(np.mean(pose**2)**.5)) if reached else None)
    return row


def evaluate(package):
    cases=[]
    for seed in (103,287):
        for direction in (0,90,180,270):
            for fraction,duration in ((.07,.25),(.15,1.),(.20,1.)):
                cases.append(trial(package,[0.,0.,0.],direction,fraction,duration,seed))
        cases.append(trial(package,[0.,0.,0.],0,0.,1.,seed))
    walking=[]
    for cmd,angle in [([.5,0,0],90),([.3,0,0],180),([-.3,0,0],0),
                      ([0,.3,0],270),([0,-.3,0],90),([0,0,1.],0),([0,0,-1.],180)]:
        walking.append(trial(package,cmd,angle,.13,.9,103))
    hard=[r for r in cases if r['fraction']>=.15]
    controls=[r for r in cases if r['fraction']<.15]
    return dict(standing=cases,moving=walking,hard_n=len(hard),
                directional_step_during_force=sum(r['in_force_steps']>0 for r in hard),
                directional_step_and_final_stance=sum(r['step_and_final_stance'] for r in hard),
                hard_survived=sum(not r['fell'] for r in hard),control_n=len(controls),
                control_still_and_default=sum(r['released_and_settled'] and not r['unloaded_either_foot'] for r in controls),
                moving_survived=sum(not r['fell'] for r in walking),moving_n=len(walking))


def evaluate_standing_kicks(package):
    """Isolated zero-command velocity impulses, scored over the first second and at +4 s."""
    rows = []
    for seed in (103, 287):
        for direction in (0, 90, 180, 270):
            for speed in (.25, .5):
                row = trial(package, [0., 0., 0.], direction, 0., 1., seed, kick_mps=speed)
                row['delta_v_mps'] = speed
                row['steps_first_second'] = row.pop('in_force_steps')
                row.pop('fraction')
                row.pop('duration_s')
                rows.append(row)
    return dict(n=len(rows), survived=sum(not row['fell'] for row in rows),
                directional_step=sum(row['steps_first_second'] > 0 for row in rows),
                step_and_settled=sum(row['step_and_final_stance'] for row in rows),
                trials=rows)
