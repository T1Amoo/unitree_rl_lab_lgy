"""V7 environment with the new per-joint PACE fit and dyno-constrained DC curve."""
import math
from isaaclab.utils import configclass
from ..w1196_v7.body_env_cfg import W1196V7EnvCfg
from ..w1196_v6.body_env_cfg import apply_pace as apply_v6_pace


@configclass
class W1196V8EnvCfg(W1196V7EnvCfg):
    pass


def apply_pace(cfg, path):
    data = apply_v6_pace(cfg, path)
    envelope = data['torque_speed_envelope']
    assert envelope['format'] == 'w1196_v8_dyno_candidate_v1'
    assert not envelope['full_envelope_measured']
    for name, actuator in cfg.scene.robot.actuators.items():
        group = envelope['groups']['small' if name.endswith('6') else 'large']
        assert actuator.effort_limit == group['effort_limit']
        assert actuator.velocity_limit == group['velocity_limit']
        assert actuator.effort_limit_sim == group['effort_limit']
        assert actuator.velocity_limit_sim == group['velocity_limit']
        assert math.isclose(group['saturation_effort'], group['effort_limit'] /
                            (1-group['constant_torque_to_rad_s']/group['velocity_limit']))
        actuator.saturation_effort = group['saturation_effort']
    return data
