"""Matched starts, immediate releases, and clock-gated starts in flat CPU MuJoCo."""
import argparse
import contextlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
from evaluate_stand_pose import Replay


def trial(robot, vx, hold_ticks, arrival, anchor=None, *, single_anchor=False, axis=0, directional=False):
    robot.command[:] = 0.
    robot.reset()
    dt = robot.policy.step_dt
    cycle = round(robot.policy.gait_period/dt)
    for _ in range(150+arrival):
        robot.step()
        if robot.fallen:
            return dict(fell=True, phase="initial_stand")
    spacing = cycle if single_anchor else cycle//2
    wait = 0 if anchor is None else (anchor-robot.policy.policy_step) % spacing
    rot = robot.data.xmat[robot.base].reshape(3,3)
    direction = np.arctan2(rot[1,0],rot[0,0])
    fwd = np.array([np.cos(direction), np.sin(direction)])
    left = np.array([-fwd[1], fwd[0]])
    start = robot.data.xpos[robot.base,:2].copy()
    track = []
    twist = np.zeros(6)
    cross = cross10 = None
    for tick in range(hold_ticks+125):
        # The release is on the same operator tick in both experiments.
        robot.command[:] = 0.
        if wait <= tick < hold_ticks:
            robot.command[axis] = vx
        robot.step()
        r = robot.data.xmat[robot.base].reshape(3,3)
        diff = robot.data.xpos[robot.base,:2]-start
        heading = np.arctan2(r[1,0],r[0,0])-direction
        heading = np.rad2deg(np.arctan2(np.sin(heading),np.cos(heading)))
        x, y = diff @ fwd, diff @ left
        track.append([x,y,heading,np.rad2deg(robot.tilt),np.rad2deg(np.arcsin(np.clip(-r[2,0],-1,1))),
                      robot.rows[-1][4],robot.rows[-1][5]])
        if directional:
            mujoco.mj_objectVelocity(robot.model, robot.data, mujoco.mjtObj.mjOBJ_BODY, robot.base, twist, 1)
            roll = np.rad2deg(np.arctan2(r[2,1], r[2,2]))
            track[-1].extend((robot.rows[-1][6], roll, twist[0], twist[1]))
        if cross is None and tick<hold_ticks and x >= 5.:
            cross = dict(side_cm=100*y,yaw_deg=heading,time_s=(tick+1)*dt)
        if cross10 is None and tick<hold_ticks and x >= 10.:
            cross10 = dict(side_cm=100*y,yaw_deg=heading,time_s=(tick+1)*dt)
        if robot.fallen:
            return dict(fell=True, time_s=(tick+1)*dt, phase='moving' if tick<hold_ticks else 'braking',
                        crossing=cross, delay_s=wait*dt)
    a=np.array(track)
    brake=a[hold_ticks:]
    xy_at_release=a[hold_ticks-1,:2]
    distance=np.linalg.norm(brake[:,:2]-xy_at_release,axis=1)
    cycles=np.array([a[i:i+cycle,2].mean() for i in range(150,hold_ticks-cycle+1,cycle)])
    drift=float(np.polyfit(np.arange(len(cycles))*cycle*dt,cycles,1)[0]) if len(cycles)>1 else None
    settled_speed=np.linalg.norm(brake[-50:,5:7],axis=1)
    extra = {}
    if directional:
        extra = dict(command_axis=axis, axis_target=vx,
                     pre_release_axis_speed=float(a[max(wait,hold_ticks-15):hold_ticks,5+axis].mean()),
                     brake_abs_roll_deg=float(np.abs(brake[:,8]).max()),
                     brake_pitch_rate_peak_rad_s=float(np.abs(brake[:,10]).max()),
                     brake_roll_rate_peak_rad_s=float(np.abs(brake[:,9]).max()),
                     brake_yaw_rate_rms_rad_s=float(np.sqrt(np.mean(brake[-50:,7]**2))))
    return dict(**extra, fell=False, command_vx=vx if axis==0 else 0., hold_s=hold_ticks*dt, delay_s=wait*dt, arrival_s=arrival*dt,
                anchor_s=None if anchor is None else anchor*dt, single_anchor=single_anchor,
                crossing=cross, crossing_10m=cross10,
                start_max_tilt_deg=float(a[wait:min(hold_ticks,wait+60),3].max()),
                pre_release_mean_vx=float(a[max(wait,hold_ticks-15):hold_ticks,5].mean()),
                brake_max_tilt_deg=float(brake[:,3].max()), brake_min_pitch_deg=float(brake[:,4].min()),
                brake_max_distance_cm=float(100*distance.max()), residual_speed_rms_mps=float(np.mean(settled_speed**2)**.5),
                steady_yaw_deg_s=drift)


def evaluate_transitions(package, six_directions=False):
    robot = Replay(package)
    cases = [('fwd_short',0,.5,40), ('back_short',0,-.3,40), ('back_long',0,-.3,200), ('fwd_5m',0,.5,650)]
    if six_directions:
        for label,axis,target in [('left',1,.3),('right',1,-.3),('yaw_left',2,1.),('yaw_right',2,-1.)]:
            cases.extend([(label+'_short',axis,target,40),(label+'_long',axis,target,200)])
    return {f'{label}_{phase}':trial(robot,target,duration,phase,axis=axis,directional=six_directions)
            for label,axis,target,duration in cases for phase in (0,10,20)}


def failures(candidate, walk, stand):
    failed=[]
    for key,test in candidate.items():
        refs=[r[key] for r in (walk,stand) if not r[key]['fell']]
        if test['fell'] or not refs:
            failed.append([key,'fall_or_no_reference'])
            continue
        # Actual commanded movement is required; a stationary actor cannot pass braking.
        target = test.get('axis_target',test['command_vx'])
        if test.get('pre_release_axis_speed',test['pre_release_mean_vx']) * np.sign(target) < .55 * abs(target):
            failed.append([key,'movement_before_release'])
        for metric,margin in [('start_max_tilt_deg',3.),('brake_max_tilt_deg',3.),
                              ('brake_max_distance_cm',3.),('residual_speed_rms_mps',.03)]:
            if test[metric] > max(r[metric] for r in refs)+margin:
                failed.append([key,metric])
        if 'command_axis' in test:
            if test['brake_max_tilt_deg'] > 5.:
                failed.append([key,'brake_tilt_over_5deg'])
            metrics = [[('brake_pitch_rate_peak_rad_s', .20)],
                       [('brake_abs_roll_deg', 2.), ('brake_roll_rate_peak_rad_s', .20)],
                       [('brake_yaw_rate_rms_rad_s', .05)]][test['command_axis']]
            for metric, margin in metrics:
                if test[metric] > stand[key].get(metric, float('inf')) + margin:
                    failed.append([key,metric])
        if key.startswith('fwd_5m'):
            a,b=test['crossing'],walk[key].get('crossing')
            if not a or not b or abs(a['side_cm'])>abs(b['side_cm'])+10 or abs(a['yaw_deg'])>abs(b['yaw_deg'])+3:
                failed.append([key,'multi_phase_straight'])
    return failed


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('package',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
        robot=Replay(args.package)
        rows=[trial(robot,vx,duration,offset,anchor)
              for vx,duration in ((.5,650),(-.3,40))
              for anchor in (None,0,5,10) for offset in range(0,30,5)]
    args.output.write_text(json.dumps(dict(checkpoint_sha256=json.loads((args.package/'manifest.json').read_text())['checkpoint_sha256'],rows=rows),indent=2,allow_nan=False)+'\n')
