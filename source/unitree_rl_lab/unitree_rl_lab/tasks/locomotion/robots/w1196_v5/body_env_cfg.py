"""V2/V4 objectives with the unmodified official PACE 0.2.0 DC actuator."""
import hashlib
import json
from pathlib import Path
from isaaclab.utils import configclass
from pace_sim2real.utils import PaceDCMotorCfg
from ..w1196_v2.body_env_cfg import W1196V2EnvCfg

NAMES=[f'{s}{i}' for s in 'LR' for i in range(1,7)]


def official_actuators(parameters=None, max_delay=None):
    groups={}
    for name in NAMES:
        ankle=name.endswith('6');p=parameters[name] if parameters else {}
        effort=5.8 if ankle else 26.;speed=29. if ankle else 6.
        groups[name]=PaceDCMotorCfg(joint_names_expr=['joint_'+name],
            stiffness=50. if ankle else 300.,damping=1. if ankle else 5.,
            effort_limit=effort,effort_limit_sim=effort,saturation_effort=effort,
            velocity_limit=speed,velocity_limit_sim=speed,
            armature=p.get('armature',.00219 if ankle else .0509),
            friction=p.get('static_dynamic_friction',0. if ankle else .5),
            dynamic_friction=p.get('static_dynamic_friction',0. if ankle else .5),
            viscous_friction=p.get('viscous_friction',.54 if ankle else 0.),
            encoder_bias=0.,delay_mode='command',
            max_delay=int(max_delay if max_delay is not None else p.get('command_delay_steps',0)))
    return groups


@configclass
class W1196V5EnvCfg(W1196V2EnvCfg):
    pace_parameters_sha256: str=''
    pace_parameters: dict={}

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators=official_actuators()


def apply_pace(cfg,path):
    path=Path(path);data=json.loads(path.read_text())
    if data['model_type']!='official_pace_dc_v0.2.0' or data['delay_mode']!='command':
        raise ValueError('V5 requires parameters fitted with official PaceDCMotor command delay')
    if set(data['joints'])!=set(NAMES) or data['dt']!=cfg.sim.dt or data['encoder_zero_bias']:
        raise ValueError('Joint, timestep or encoder contract mismatch')
    for p in data['joints'].values():
        if p['encoder_bias']!=0. or not 0<=p['command_delay_steps']<=6:
            raise ValueError('Unsupported bias/delay')
    cfg.scene.robot.actuators=official_actuators(data['joints'])
    cfg.pace_parameters=data;cfg.pace_parameters_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def verify_objectives(cfg):
    ref=W1196V2EnvCfg()
    for field in ('rewards','commands','events','curriculum','actions','observations','terminations','gait'):
        assert getattr(cfg,field).to_dict()==getattr(ref,field).to_dict(),field
    assert cfg.sim.dt==ref.sim.dt and cfg.decimation==ref.decimation
    assert cfg.episode_length_s==ref.episode_length_s
    assert not hasattr(cfg.events,'joint_zero_bias')
    return True
