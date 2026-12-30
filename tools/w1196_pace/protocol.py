"""W1196 identification contract and excitation; no ROS, Torch or hardware I/O."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'deploy/rl_real_py'))
from rl_real_py.deployment_config import load_settings, check_multi_pd

NAMES = [f'{side}{i}' for side in 'LR' for i in range(1, 7)]
DT = .005


def contract():
    cfg, run, root = load_settings(ROOT/'deploy/rl_real_py/configs/common.yaml')
    check_multi_pd(cfg)
    dep_path = run/'params/deploy.yaml'
    dep = yaml.safe_load(dep_path.read_text())
    order = [dep['joint_names'].index('joint_'+name) for name in NAMES]
    if cfg['joint_index_in_real'] != NAMES or cfg['hardware']['joint_command_space'] != 'model_joint':
        raise ValueError('Identification requires the reviewed model_joint L1..L6,R1..R6 convention')
    if any(a['torque_model'] != 'implicit_pd' for a in dep['actuators'].values()):
        raise ValueError('Original implicit PD contract required')
    values = {key: np.asarray(dep[key], float)[order].tolist() for key in
              ('stiffness', 'damping', 'armature', 'friction', 'dynamic_friction', 'viscous_friction', 'effort')}
    policy_names = [dep['joint_names'][i] for i in dep['joint_ids_map']]
    values['default_joint_pos'] = [dep['default_joint_pos'][policy_names.index('joint_'+n)] for n in NAMES]
    files = [dep_path, ROOT/'deploy/control_ws/src/armcontrol/config/motors.yaml',
             ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196/w1196.usd']
    return {**values, 'joint_names': NAMES, 'dt': DT, 'joint_command_space': 'model_joint',
            'encoder_bias': [0.]*12, 'topics': cfg['topics'], 'hardware': cfg['hardware'],
            'hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


@dataclass(frozen=True)
class Chirp:
    joint: str = 'L1'
    amplitude: float = .03
    f0: float = .1
    f1: float = 1.
    duration: float = 20.
    before: float = 2.
    after: float = 2.
    taper: float = 2.

    def __post_init__(self):
        vals = [v for k, v in asdict(self).items() if k != 'joint']
        if self.joint not in NAMES or not np.isfinite(vals).all():
            raise ValueError('Invalid joint or nonfinite chirp settings')
        if not (0 < self.amplitude <= .15 and 0 < self.f0 <= self.f1 <= 5):
            raise ValueError('Use amplitude (0,.15] rad and 0 < f0 <= f1 <= 5 Hz')
        if not (2 <= self.duration <= 60 and 1 <= self.before <= 10 and 1 <= self.after <= 10
                and .2 <= self.taper <= self.duration/2):
            raise ValueError('Invalid duration, hold or taper')
        if self.peak_speed() > .8:
            raise ValueError('Proposed target speed exceeds .8 rad/s; reduce amplitude/frequency')

    @property
    def total(self):
        return self.before+self.duration+self.after

    def offset(self, t):
        u = np.clip(np.asarray(t)-self.before, 0., self.duration)
        envelope = np.sin(np.minimum(u/self.taper, 1.)*np.pi/2)**2
        envelope *= np.sin(np.minimum((self.duration-u)/self.taper, 1.)*np.pi/2)**2
        phase = 2*np.pi*(self.f0*u + .5*(self.f1-self.f0)/self.duration*u*u)
        return self.amplitude*envelope*np.sin(phase)

    def peak_speed(self):
        t = np.arange(0., self.total+DT/2, DT)
        return float(np.max(np.abs(np.diff(self.offset(t))/DT)))

    def target(self, center, t):
        q = np.asarray(center, float).copy()
        if q.shape != (12,) or not np.isfinite(q).all():
            raise ValueError('Need 12 finite center angles')
        q[NAMES.index(self.joint)] += self.offset(t)
        return q

    def check_window(self, center, lower, upper):
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError('Explicit observed mechanical clearance window required')
        q = float(np.asarray(center)[NAMES.index(self.joint)])
        if q-self.amplitude < lower or q+self.amplitude > upper:
            raise ValueError(f'Test center {q:.5f} ± {self.amplitude} outside [{lower},{upper}]')


@dataclass(frozen=True)
class Preparation:
    """Slow command interpolation, then a continuous measured settling interval.

    These are trajectory/acceptance limits, not motor firmware or actuator settings.
    """
    max_target_speed: float = .2
    minimum_duration: float = 1.
    position_tolerance: float = .03
    velocity_tolerance: float = .05
    stable_seconds: float = 2.
    settling_timeout: float = 15.

    def duration(self, initial, goal):
        initial, goal = np.asarray(initial, float), np.asarray(goal, float)
        if initial.shape != (12,) or goal.shape != (12,) or not np.isfinite([initial,goal]).all():
            raise ValueError('Preparation requires 12 finite initial and goal angles')
        return max(self.minimum_duration, float(np.max(np.abs(goal-initial)))*np.pi/(2*self.max_target_speed))

    def target(self, initial, goal, elapsed):
        duration = self.duration(initial, goal)
        ratio = np.clip(elapsed/duration, 0., 1.)
        return np.asarray(initial, float)+(np.asarray(goal, float)-initial)*(.5-.5*np.cos(np.pi*ratio))

    def settled(self, latest, goal):
        return bool(np.max(np.abs(np.asarray(latest['joint']['q'])-goal)) <= self.position_tolerance
                    and np.max(np.abs(latest['joint']['dq'])) <= self.velocity_tolerance)


def add_pose_args(parser):
    parser.add_argument('--pose', choices=('training','current'), default='training',
                        help='training: LB+START prepares default pose; fresh START alone starts chirp')
    support=parser.add_mutually_exclusive_group()
    support.add_argument('--support-l2-deg',type=int,choices=(0,90),default=0,
                         help='Right-leg tests: real L2 +90 degrees; simulated L2 remains at its default')
    support.add_argument('--support-r2-deg',type=int,choices=(0,-90),default=0,
                         help='Left-leg tests: real R2 -90 degrees; simulated R2 remains at its default')


def support_selection(test_joint, pose, l2_degrees=0, r2_degrees=0):
    if l2_degrees not in (0,90) or r2_degrees not in (0,-90) or (l2_degrees and r2_degrees):
        raise ValueError('Choose L2 +90 OR R2 -90 support, not both')
    if (l2_degrees or r2_degrees) and pose!='training':
        raise ValueError('Support pose requires training preparation')
    if l2_degrees and test_joint not in NAMES[6:]:
        raise ValueError('L2 support is for right-leg tests only')
    if r2_degrees and test_joint not in NAMES[:6]:
        raise ValueError('R2 support is for left-leg tests only')
    return ('R2',r2_degrees) if r2_degrees else ('L2',l2_degrees)


def support_pose(cfg, degrees=0, *, joint='L2'):
    if joint not in ('L2','R2') or degrees not in (0,90 if joint=='L2' else -90):
        raise ValueError('Only L2 +90 or R2 -90 support poses are supported')
    pose=np.asarray(cfg['default_joint_pos'],float).copy()
    if degrees:pose[NAMES.index(joint)]=np.deg2rad(degrees)
    return pose


def support_preparation(degrees=0):
    if degrees not in (0,90,-90):raise ValueError('Unsupported support pose')
    # Operator requested a 90-degree transition in four seconds. Smooth interpolation
    # peaks at 0.617 rad/s; this changes trajectory timing only, not motor gains.
    return Preparation(max_target_speed=.65,minimum_duration=4.) if degrees else Preparation()


def support_override_index(active_joint, override, joint_names, defaults):
    """Validate the recorded support side/sign before mapping only that joint in simulation."""
    joint=override['joint']
    if joint_names!=NAMES or joint not in ('L2','R2'):
        raise ValueError('Unsupported support pose joint/order')
    degrees=90 if joint=='L2' else -90
    support_selection(active_joint,'training',degrees if joint=='L2' else 0,degrees if joint=='R2' else 0)
    index=NAMES.index(joint)
    if (not np.isfinite([override['real_target_rad'],override['simulation_target_rad']]).all()
            or abs(override['real_target_rad']-np.deg2rad(degrees))>1e-6
            or abs(override['simulation_target_rad']-defaults[index])>1e-6):
        raise ValueError('Inconsistent support pose angle or simulation default')
    return index


@dataclass(frozen=True)
class Guards:
    timeout: float = .1
    joy_timeout: float = .4
    max_tracking_error: float = .12
    max_velocity: float = 1.5
    max_mos: float = 65.
    max_rotor: float = 60.


def rotation_distance(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a,b]).all():
        raise ValueError('Invalid IMU quaternion')
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if min(na, nb) < .9 or max(na, nb) > 1.1:
        raise ValueError('IMU quaternion is not normalized')
    return float(2*np.arccos(np.clip(abs(np.dot(a/na,b/nb)),0.,1.)))


def guard_reason(latest, now, target=None, guards=Guards(), require_joy=True):
    keys = ('joint','imu','health','joy') if require_joy else ('joint','imu','health')
    for key in keys:
        if key not in latest:
            return f'missing {key}'
        age = now-latest[key]['t']
        if not 0 <= age <= (guards.joy_timeout if key == 'joy' else guards.timeout):
            return f'stale {key}'
    try:
        j, imu = latest['joint'], latest['imu']
        q, dq, h = np.asarray(j['q']), np.asarray(j['dq']), np.asarray(latest['health']['values']).reshape(12,4)
        if q.shape != (12,) or dq.shape != (12,) or not np.isfinite(np.r_[q,dq,h.ravel()]).all():
            return 'invalid motor feedback'
        if np.any(h[:,1] != 1) or np.any(h[:,0] < 0) or np.any(h[:,0] > guards.timeout):
            return 'motor disabled, faulty or stale'
        if np.any(h[:,2] >= guards.max_mos) or np.any(h[:,3] >= guards.max_rotor):
            return 'motor temperature'
        if np.max(np.abs(dq)) > guards.max_velocity:
            return 'joint velocity'
        omega = np.asarray(imu['omega'])
        rotation_distance(imu['quaternion'],imu['quaternion'])
        if omega.shape != (3,) or not np.isfinite(omega).all():
            return 'invalid IMU angular velocity'
        # Base orientation and angular-speed magnitudes are recorded, not used
        # as motion gates. dataset.py still checks fixed-base fitting quality.
        if target is not None and np.max(np.abs(q-target)) > guards.max_tracking_error:
            return 'tracking error'
    except (ValueError, TypeError, KeyError):
        return 'malformed feedback'
    return None


def add_chirp_args(parser):
    parser.add_argument('--joint', choices=NAMES, default='L1')
    for name, default in asdict(Chirp()).items():
        if name != 'joint': parser.add_argument('--'+name, type=float, default=default)


def chirp_from_args(args):
    return Chirp(**{key:getattr(args,key) for key in asdict(Chirp())})


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)
