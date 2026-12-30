"""Fixed, paired nominal MuJoCo tests for standing recovery and the return to walking."""
import math

import mujoco
import numpy as np

from sim2sim import Replay


def count_steps(rows, feet, first, end):
    """Unloading, a new landing, and at least two centimetres of foot replacement."""
    stop = next((i for i in range(first,end) if rows[i,10]>math.radians(20)),end)
    count = 0
    for foot in range(2):
        load = rows[:stop,-4+foot]
        i = first
        while i<stop:
            if load[i]>=5:
                i += 1
                continue
            j = i
            while j<stop and load[j]<5:
                j += 1
            if (j-i>=3 and j+2<stop and np.all(load[j:j+3]>=5)
                    and np.linalg.norm(feet[j+2,foot]-feet[i-1,foot])>=.02):
                count += 1
            i = j
    return count


def trial(package, level, seed, command=None):
    replay = Replay(package)
    rng = np.random.default_rng(seed)
    dt = replay.policy.step_dt
    # These starts and fractional directions are fixed across checkpoints.
    replay.data.qpos[replay.qpos] += rng.uniform(-.007,.007,len(replay.qpos))
    mujoco.mj_forward(replay.model,replay.data)
    onset = round(((8 if command is not None else 3)+rng.uniform(-.18,.18))/dt)
    release = onset+round(.20/dt)
    restart = release+round(4/dt)
    end = restart + (round(4/dt) if command is not None else 0)
    if level==0 and command is None:
        end = onset+round(10/dt)
    heading = math.pi+rng.uniform(-.10,.10)
    force = replay.model.body_mass.sum()*abs(replay.model.opt.gravity[2])*level
    push = np.array([math.cos(heading),math.sin(heading)])*force
    feet = []
    for i in range(end):
        if command is not None:
            walking = round(2/dt)<=i<round(5/dt) or i>=restart
            replay.command[:] = command if walking else [0,0,0]
        replay.data.xfrc_applied[replay.base,:2] = push if onset<=i<release else 0.
        replay.step()
        feet.append(replay.data.xpos[replay.feet,:2].copy())
        if replay.fallen:
            break
    rows = np.asarray(replay.rows)
    feet = np.asarray(feet)
    stop = min(restart if command is not None else end,len(rows))
    quiet = (np.linalg.norm(rows[:,4:6],axis=1)<.10)&(np.rad2deg(rows[:,10])<5)
    initially_quiet = len(quiet)>=onset and bool(np.all(quiet[onset-25:onset]))
    settled = next((i for i in range(release+24,stop) if quiet[i-24:i+1].all()),None)
    recovered = initially_quiet and settled is not None and (not replay.fallen or len(rows)>restart)
    steps = count_steps(rows,feet,onset,stop)
    sample = dict(seed=seed, weight_fraction=level, fell=bool(replay.fallen), initially_quiet=initially_quiet,
                  recovered=bool(recovered), steps=steps, recovery_s=None if settled is None else (settled-release+1)*dt)
    if level==0 and command is None:
        sample['drift_m'] = float(np.linalg.norm(rows[-1,7:9]-rows[onset-1,7:9])) if len(rows)>=onset else None
        sample['quiet_fraction'] = float(quiet[onset:].mean()) if len(quiet)>onset else 0.
    if command is not None:
        sample['restart_velocity_xy_yaw'] = rows[-50:,4:7].mean(0).tolist() if len(rows)==end else None
    return sample


def evaluate_recovery(package):
    output = {}
    for name,low,high in [('unforced',0.,0.),('light',.08,.10),('critical',.15,.18)]:
        levels = np.linspace(low,high,20)
        output[name] = [trial(package,float(fraction),7981+i) for i,fraction in enumerate(levels)]
    commands = {'forward':[.3,0,0],'reverse':[-.3,0,0],'left':[0,.3,0],'right':[0,-.3,0]}
    output['restart'] = {name:trial(package,.16,7981,cmd) for name,cmd in commands.items()}
    output['counts'] = dict(
        quiet_no_step=sum(not x['fell'] and x['steps']==0 and x['quiet_fraction']>=.95 and x['drift_m'] is not None
                          and x['drift_m']<=.02 for x in output['unforced']),
        light_recovery_no_step=sum(x['recovered'] and not x['fell'] and x['steps']==0 for x in output['light']),
        critical_recovery=sum(x['recovered'] and not x['fell'] for x in output['critical']),
        critical_step_and_recovery=sum(x['recovered'] and not x['fell'] and x['steps']>0 for x in output['critical']),
        restart_after_recovery=sum(x['recovered'] and not x['fell'] and
            np.dot(x['restart_velocity_xy_yaw'],commands[k])>.5*np.dot(commands[k],commands[k])
            for k,x in output['restart'].items()))
    output['counts'] = {k:int(v) for k,v in output['counts'].items()}
    return output
