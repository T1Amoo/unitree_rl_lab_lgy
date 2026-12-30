"""Approved high-speed plan and deterministic controller; no device access."""
from dataclasses import dataclass, asdict
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from protocol import ROOT, NAMES, DT, Chirp, Guards, guard_reason, support_pose

PLAN_PATH = ROOT/'tools/w1196_pace/plans/w1196_highspeed_retest_20261106.json'
PROFILE = 'w1196_highspeed_retest_v1'
PUBLICATION_REVISION = 'published_target_transaction_20261107'
MODEL_PATH = ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196.xml'


def joint_limits():
    joints={x.attrib['name']:x for x in ET.parse(MODEL_PATH).getroot().iter('joint') if 'name' in x.attrib}
    limits=np.asarray([[float(v) for v in joints['joint_'+n].attrib['range'].split()] for n in NAMES])
    if limits.shape!=(12,2) or not np.isfinite(limits).all() or np.any(limits[:,0]>=limits[:,1]):
        raise ValueError('Invalid model joint limits')
    return limits


@dataclass(frozen=True)
class Wave(Chirp):
    phase: float = 0.

    def __post_init__(self):
        if self.joint not in ('L4','R4','L6','R6'):
            raise ValueError('High-speed plan only covers L4/R4/L6/R6')
        if not np.isfinite([v for k,v in asdict(self).items() if k!='joint']).all():
            raise ValueError('Nonfinite waveform')
        if not (0 < self.amplitude <= (.4 if self.joint.endswith('4') else .2)
                and 0 < self.f0 <= self.f1 <= 4. and 2 <= self.duration <= 60
                and 1 <= self.before <= 10 and 1 <= self.after <= 10
                and .2 <= self.taper <= self.duration/2):
            raise ValueError('Waveform outside reviewed high-speed profile')
        if self.peak_speed() > (5.01 if self.joint.endswith('4') else 2.52):
            raise ValueError('Target speed outside reviewed profile')

    def offset(self,t):
        u=np.clip(np.asarray(t)-self.before,0.,self.duration)
        e=np.sin(np.minimum(u/self.taper,1.)*np.pi/2)**2
        e*=np.sin(np.minimum((self.duration-u)/self.taper,1.)*np.pi/2)**2
        return self.amplitude*e*np.sin(self.phase+2*np.pi*(self.f0*u+.5*(self.f1-self.f0)/self.duration*u*u))


def load_plan(joint, *, fast_mock=False):
    plan=json.loads(PLAN_PATH.read_text())
    if joint not in plan['joint_order']:raise ValueError('Unsupported high-speed joint')
    family='knee' if joint.endswith('4') else 'ankle'
    steps=[]
    for row in plan['subrecords']:
        if row['family']!=family:continue
        wave=Wave(joint=joint,amplitude=row['amplitude_rad'],f0=row['f0_hz'],f1=row['f1_hz'],
            duration=4. if fast_mock else row['motion_seconds'],before=1. if fast_mock else 2.,
            after=1. if fast_mock else 2.,taper=.5 if fast_mock else 3.,phase=row['phase_rad'])
        steps.append(dict(row,wave=wave,role='repeatability' if row['group']==6 else row['role']))
    return plan,steps


def fingerprint():return hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest()


def to_json(step):return {**{k:v for k,v in step.items() if k!='wave'},'wave':asdict(step['wave'])}


def check_window(steps,lower,upper):
    if not np.isfinite([lower,upper]).all() or lower>=upper:raise ValueError('Explicit clearance window required')
    model=(0.,1.92) if steps[0]['wave'].joint.endswith('4') else (-.35,.35)
    if lower<model[0] or upper>model[1]:raise ValueError('Clearance window exceeds model joint limits')
    for s in steps:
        c=s['center_rad'];a=s['wave'].amplitude
        if c-a<lower or c+a>upper:raise ValueError('Clearance window does not cover '+s['name'])
    q0=.2 if steps[0]['wave'].joint.endswith('4') else 0.
    if not lower<=q0<=upper:raise ValueError('Clearance must include preparation/return pose')


def guard_profile(joint, wave=None, running=False):
    # Operator selected 3 rad/s for preparation/return. Sweep limits stay separate.
    if not running:
        return dict(active_velocity_rad_s=3.,active_tracking_error_rad=.12,
                    other_velocity_rad_s=3.,other_tracking_error_rad=.12)
    # During a sweep, non-test joints retain 1.5 rad/s / .12 rad checks.
    peak=wave.peak_speed() if wave is not None and running else 0.
    speed=min(6. if joint.endswith('4') else 3.5,max(1.5,1.25*peak+.3))
    # Native PACE replay predicts up to .294 rad knee lag at the 5 rad/s request.
    # Keep the old low-speed bound; grow only the tested knee's allowance with demand.
    error=(min(.35,.12+.05*max(peak-.8,0.)) if joint.endswith('4') else .15) if running else .12
    return dict(active_velocity_rad_s=speed,active_tracking_error_rad=error,
                other_velocity_rad_s=1.5,other_tracking_error_rad=.12)


class CommandDispatcher:
    """Commit a target only when publish returns; this is not a motor ACK.

    Check feedback against the last committed target before advancing the wave,
    then check the new candidate separately. A rejection immediately latches stop
    and restores the last committed target, never the rejected candidate.
    """
    def __init__(self, clock=time.monotonic):
        self.clock=clock
        self.last_target=None
        self.last_time=None
        self.publication_failed=False

    def freeze(self, engine):
        engine.target=None if self.last_target is None else self.last_target.copy()

    def diagnostic(self, engine, latest, candidate):
        q=latest.get('joint',{}).get('q')
        return dict(joint=engine.joint,limits=dict(engine.limits),
            candidate_q=None if candidate is None else candidate.tolist(),
            last_published_q=None if self.last_target is None else self.last_target.tolist(),
            last_published_t=self.last_time,measured_q=q,
            measured_dq=latest.get('joint',{}).get('dq'),
            candidate_error_rad=None if q is None or candidate is None else abs(np.asarray(q)-candidate).tolist(),
            published_error_rad=None if q is None or self.last_target is None else abs(np.asarray(q)-self.last_target).tolist())

    def tick(self, engine, now, latest, publish, *, unique=True):
        self.freeze(engine)
        events=engine.tick(now,latest,unique=unique)
        candidate=None if engine.target is None else engine.target.copy()
        if any(e['kind']=='aborted' for e in events):
            events.append(dict(kind='stop_snapshot',t=now,index=engine.index,
                               reason=engine.reason,**self.diagnostic(engine,latest,candidate)))
        if engine.state=='aborted':self.freeze(engine)
        elif candidate is not None:
            reason='competing command publisher' if not unique else engine.check(latest,now,joy=False)
            events.append(dict(kind='command_candidate',t=now,index=engine.index,
                               q=candidate.tolist(),state=engine.state,accepted=reason is None))
            if reason:
                events.append(dict(kind='command_rejected',t=now,index=engine.index,
                                   reason=reason,**self.diagnostic(engine,latest,candidate)))
                engine.stop('candidate target rejected: '+reason,now)
                events.extend(engine.events);engine.events=[]
                self.freeze(engine)
        # A held target still requires fresh, healthy feedback and sole ownership.
        if (engine.target is not None and unique and not self.publication_failed
                and engine.check(latest,now,joy=False) is None):
            target=engine.target.copy()
            try:
                publish(target.copy())
            except Exception as exc:
                self.publication_failed=True
                reason='command publication failed: '+str(exc)
                events.append(dict(kind='publication_failed',t=now,index=engine.index,
                                   reason=reason,**self.diagnostic(engine,latest,target)))
                engine.stop(reason,now)
                events.extend(engine.events);engine.events=[]
                self.freeze(engine)
            else:
                self.last_target=target;self.last_time=self.clock()
                events.append(dict(kind='command',t=self.last_time,control_t=now,
                                   q=target.tolist(),state=engine.state))
        return events


class Controller:
    def __init__(self,joint,cfg,lower,upper,*,fast_mock=False):
        self.plan,self.steps=load_plan(joint,fast_mock=fast_mock);check_window(self.steps,lower,upper)
        self.joint=joint;self.j=NAMES.index(joint);self.cfg=cfg;self.lower=lower;self.upper=upper
        self.support_joint='R2' if joint.startswith('L') else 'L2'
        self.support_degrees=-90 if joint.startswith('L') else 90
        self.prepared=support_pose(cfg,self.support_degrees,joint=self.support_joint)
        self.center=self.prepared.copy();self.target=None;self.state='waiting';self.reason=None
        self.index=0;self.completed=[];self.events=[];self.previous=[];self.released=False
        self.motion_start=None;self.stable_since=None;self.transition_start=None;self.transition_initial=None
        self.pause_start=None;self.started=None;self.last_tick=None
        self.first_transition=False;self.model_limits=joint_limits()
        self.transition_seconds=4.;self.stable_seconds=.3 if fast_mock else 2.
        self.pause_seconds=.5 if fast_mock else 5.;self.fast_mock=fast_mock
        self.limits=guard_profile(joint)

    @property
    def step(self):return self.steps[self.index]

    def emit(self,kind,now,**data):self.events.append(dict(kind=kind,t=now,index=self.index,**data))

    def stop(self,reason,now):
        if self.state in ('aborted','complete'):return
        self.reason=reason;self.state='aborted';self.emit('aborted',now,reason=reason)

    def check(self,latest,now,*,joy=True):
        limits=self.limits
        reason=guard_reason(latest,now,None,Guards(max_velocity=max(limits['other_velocity_rad_s'],limits['active_velocity_rad_s'])),require_joy=joy)
        if reason:return reason
        q=np.asarray(latest['joint']['q']);dq=np.asarray(latest['joint']['dq']);other=np.arange(12)!=self.j
        preparing=(self.state=='waiting' or
                   (self.first_transition and self.state in ('positioning','settling')))
        margin=np.full(12,.02)
        if preparing:
            # An unpowered ankle can droop just beyond the training-model range.
            # Initial targets interpolate monotonically from feedback to zero.
            # Keep this small recovery allowance out of ready/sweep/return states.
            margin[[NAMES.index('L6'),NAMES.index('R6')]]=.10
        lower=self.model_limits[:,0]-margin
        if preparing and self.joint=='L6':
            # This attended L6 fixture starts with the non-test right knee at
            # -0.090 rad. Permit only the initial inward recovery to +0.2 rad;
            # the cosine preparation is monotonic and still has tracking/speed
            # checks. Ready/sweep/return retain the original model bounds.
            lower[NAMES.index('R4')]=-.10
        outside=np.flatnonzero((q<lower)|(q>self.model_limits[:,1]+margin))
        if len(outside):
            i=int(outside[0])
            return f'{NAMES[i]} outside model range: {q[i]:.3f} rad; recheck suspended pose (no automatic angle wrapping)'
        if np.max(abs(dq[other]))>limits['other_velocity_rad_s']:return 'non-test joint velocity'
        if abs(dq[self.j])>limits['active_velocity_rad_s']:return 'active joint velocity'
        # LB+START may unfold the knee from outside its narrower sweep window.
        # Preparation stays inside model limits; the sweep window applies once ready.
        if not preparing and not self.lower<=q[self.j]<=self.upper:return 'measured joint outside inspected window'
        if self.target is not None:
            error=abs(q-self.target)
            if np.max(error[other])>.12:return 'non-test joint tracking error'
            if error[self.j]>limits['active_tracking_error_rad']:return 'active joint tracking error'
        return None

    def settled(self,latest):
        return (np.max(abs(np.asarray(latest['joint']['q'])-self.center))<=.03
                and np.max(abs(np.asarray(latest['joint']['dq'])))<=.05)

    def transition(self,now,goal,*,first=False,final=False):
        self.transition_initial=self.target.copy();self.center=goal.copy();self.transition_start=now
        self.first_transition=first;self.final_transition=final;self.stable_since=None
        self.state='returning' if final else 'positioning'
        self.limits=guard_profile(self.joint)
        self.emit('transition',now,goal=self.center.tolist(),duration=self.transition_seconds,final=final)

    def start_record(self,now,latest):
        self.state='running';self.motion_start=now;self.limits=guard_profile(self.joint,self.step['wave'],True)
        self.emit('record_started',now,center=self.center.tolist(),base_quaternion=latest['imu']['quaternion'],
                  initial_q=latest['joint']['q'],initial_dq=latest['joint']['dq'],limits=self.limits)

    def tick(self,now,latest,*,unique=True):
        if self.started is None:self.started=now
        buttons=latest.get('joy',{}).get('buttons',[])
        pressed=lambda i:len(buttons)>i and buttons[i] and (len(self.previous)<=i or not self.previous[i])
        if len(buttons)>9 and not buttons[6] and not buttons[9]:self.released=True
        if pressed(1):self.stop('operator B',now)
        active=self.state not in ('waiting','aborted','complete')
        if active:
            reason=self.check(latest,now)
            if not unique:reason='competing command publisher'
            if self.last_tick is not None and now-self.last_tick>.025:reason='control scheduling gap >25ms'
            if reason:self.stop(reason,now)
        if self.state in ('waiting','ready') and pressed(6):
            reason=self.check(latest,now)
            axes=latest.get('joy',{}).get('axes',[])
            if len(axes)!=6 or any(abs(axes[i])>.12 for i in (0,1,2)) or any(buttons[11:15]):reason='gamepad not centered'
            if now-self.started<2 or not self.released:reason='release keys and wait for discovery'
            if not unique:reason='competing command publisher'
            if self.state=='waiting' and not buttons[9]:reason='LB+START prepares; START after ready'
            if self.state=='ready' and (buttons[9] or not self.settled(latest) or self.stable_since is None
                    or now-self.stable_since<self.stable_seconds):reason='release LB and wait for stable prepared pose'
            if reason:self.emit('refused',now,reason=reason)
            else:
                self.released=False
                if self.state=='waiting':
                    self.target=np.asarray(latest['joint']['q'],float).copy()
                    self.emit('record_open',now)
                    self.transition(now,self.prepared,first=True)
                else:self.start_record(now,latest)
        if self.state in ('positioning','returning'):
            u=np.clip((now-self.transition_start)/self.transition_seconds,0.,1.)
            self.target=self.transition_initial+(self.center-self.transition_initial)*(.5-.5*np.cos(np.pi*u))
            if u>=1:
                self.state='settling';self.settling_start=now;self.stable_since=None
        if self.state in ('settling','ready'):
            if self.settled(latest):
                if self.stable_since is None:self.stable_since=now
            else:self.stable_since=None
            if self.state=='settling':
                stable=self.stable_since is not None and now-self.stable_since>=self.stable_seconds
                if stable:
                    if self.final_transition:
                        self.state='complete';self.emit('complete',now)
                    elif self.first_transition:
                        self.state='ready';self.released=False;self.emit('ready',now)
                    else:self.start_record(now,latest)
                elif now-self.settling_start>15:self.stop('settling timeout',now)
        if self.state=='intermission' and now-self.pause_start>=self.pause_seconds:
            self.index+=1
            if any(x not in self.completed for x in self.step['requires_completed']):
                self.stop('missing prerequisite record',now)
            else:
                # The current all-or-abort sequence never skips a failed speed tier.
                # Resolve the repeat from completed records and preserve its source.
                if 'selection' in self.step:
                    source=next((s for s in self.steps if s['name']==next((n for n in self.step['selection']['candidates'] if n in self.completed),None)),None)
                    if source is None:self.stop('no complete high-speed tier to repeat',now)
                    else:
                        self.step['wave']=source['wave'];self.step['center_rad']=source['center_rad'];self.step['selected_reference']=source['name']
                if self.state!='aborted':
                    self.emit('record_open',now);goal=self.prepared.copy();goal[self.j]=self.step['center_rad']
                    self.transition(now,goal)
        if self.state=='running':
            elapsed=now-self.motion_start;self.target=self.step['wave'].target(self.center,elapsed)
            if elapsed>=self.step['wave'].total:
                self.target=self.center.copy();self.completed.append(self.step['name'])
                self.emit('record_complete',now,motion_start=self.motion_start,motion_end=now)
                if self.index+1<len(self.steps):self.state='intermission';self.pause_start=now
                else:self.transition(now,self.prepared,final=True)
        self.previous=list(buttons);self.last_tick=now
        events=self.events;self.events=[]
        return events
