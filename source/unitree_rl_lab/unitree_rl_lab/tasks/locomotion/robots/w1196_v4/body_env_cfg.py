"""V4: original V2 task/rewards/PPO, fitted PACE dynamics only; no encoder bias."""
import hashlib
import json
import math
from pathlib import Path
from isaaclab.utils import configclass
from ..w1196_v2.body_env_cfg import W1196V2EnvCfg
from .actuator import PaceImplicitActuatorCfg


@configclass
class W1196V4EnvCfg(W1196V2EnvCfg):
    pace_parameters_sha256: str=''
    pace_parameters: dict={}


def apply_pace(cfg,path,*,diagnostic=False):
    path=Path(path);data=json.loads(path.read_text())
    if data.get('diagnostic_only',False) and not diagnostic:
        raise ValueError('Diagnostic parameters cannot start formal V4 training')
    expected=[f'{side}{i}' for side in 'LR' for i in range(1,7)]
    if set(data['joints'])!=set(expected):raise ValueError('Need all twelve fitted joints')
    for name,p in data['joints'].items():
        upper=.02 if name.endswith('6') else .2
        for field,lo,hi in [('armature',1e-5,upper),('viscous_friction',0.,1.5),('static_dynamic_friction',0.,1.)]:
            if not isinstance(p[field],(int,float)) or not math.isfinite(p[field]) or not lo<=p[field]<=hi:
                raise ValueError((name,field,p[field]))
        delay=p['command_delay_steps']
        if isinstance(delay,bool) or not isinstance(delay,int) or not 0<=delay<=6:raise ValueError('Invalid delay')
        if p['encoder_bias']!=0. or abs(p['command_delay_seconds']-delay*.005)>1e-9:raise ValueError('Bias or time-step mismatch')
    if cfg.sim.dt!=.005:raise ValueError('PACE was identified at 200 Hz')
    for group,old in list(cfg.scene.robot.actuators.items()):
        names=[n for n in expected if (n.endswith('6') if group=='ankle_roll' else not n.endswith('6'))]
        params={k:v for k,v in vars(old).items() if k!='class_type'}
        params.update(armature={'joint_'+n:data['joints'][n]['armature'] for n in names},
            viscous_friction={'joint_'+n:data['joints'][n]['viscous_friction'] for n in names},
            friction={'joint_'+n:data['joints'][n]['static_dynamic_friction'] for n in names},
            dynamic_friction={'joint_'+n:data['joints'][n]['static_dynamic_friction'] for n in names},
            command_delay_steps={'joint_'+n:data['joints'][n]['command_delay_steps'] for n in names})
        cfg.scene.robot.actuators[group]=PaceImplicitActuatorCfg(**params)
    cfg.pace_parameters=data
    cfg.pace_parameters_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def verify_v2_equivalence(cfg):
    reference=W1196V2EnvCfg()
    for field in ('rewards','commands','events','curriculum','actions','observations','terminations','gait'):
        assert getattr(cfg,field).to_dict()==getattr(reference,field).to_dict(),field
    assert cfg.sim.dt==reference.sim.dt and cfg.decimation==reference.decimation
    assert cfg.episode_length_s==reference.episode_length_s
    for name,actuator in cfg.scene.robot.actuators.items():
        old=reference.scene.robot.actuators[name]
        for key in ('joint_names_expr','stiffness','damping','effort_limit','effort_limit_sim','velocity_limit','velocity_limit_sim'):
            assert getattr(actuator,key)==getattr(old,key),(name,key)
    assert not hasattr(cfg.events,'joint_zero_bias')
    return True
