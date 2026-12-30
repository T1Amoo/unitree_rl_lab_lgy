"""PACE fits with shared, grouped or independent per-joint episode delays."""
import math
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from ..w1196_v5.body_env_cfg import W1196V5EnvCfg, apply_pace as apply_fitted_pace, verify_objectives as verify_v2
from ..w1196_v2.body_env_cfg import W1196V2EnvCfg
from .calibration import ZeroBiasJointPositionAction, joint_pos_rel_biased, randomize_joint_zero_bias
from .delay_groups import delay_groups


def zero_bias_event(other_joint_bias_deg=None, *, j6_only=False):
    params = {'bias_range': (-0.05, 0.05), 'asset_cfg': SceneEntityCfg('robot', joint_names=['.*5'])}
    if other_joint_bias_deg is not None:
        if other_joint_bias_deg not in (0.5, 1.0):
            raise ValueError('Expected 0.5 or 1 degree for the ten additional W1196 joints')
        if j6_only:
            limit = math.radians(other_joint_bias_deg)
            params = {'bias_range': (-limit, limit), 'asset_cfg': SceneEntityCfg('robot', joint_names=['.*6'])}
        else:
            params['other_joint_bias_deg'] = other_joint_bias_deg
    elif j6_only:
        raise ValueError('The J6-only encoder profile requires its inherited angular range')
    return EventTermCfg(func=randomize_joint_zero_bias, mode='reset', params=params)


@configclass
class W1196V6EnvCfg(W1196V5EnvCfg):
    # Engineering robustness envelope, not a new fitted parameter. Add one draw
    # per robot/episode/group to each joint's unchanged measured baseline.
    pace_extra_delay_steps: tuple[int, int] = (0, 4)
    pace_randomization_profile: str = 'v6'

    def __post_init__(self):
        super().__post_init__()
        self.events.joint_zero_bias = zero_bias_event()
        self.actions.JointPositionAction.class_type = ZeroBiasJointPositionAction
        self.observations.policy.joint_pos_rel.func = joint_pos_rel_biased


def configure_randomization(cfg, profile):
    """Opt-in alignment; preserve existing V6 defaults and immutable run artifacts."""
    delay_groups(profile)  # Reject unknown profiles before changing the config.
    cfg.pace_randomization_profile = profile
    bounds = (0.3, 1.0) if profile == 'v6' else (0.1, 1.3)
    for field in ('static_friction_range', 'dynamic_friction_range'):
        cfg.events.physics_material.params[field] = bounds


def apply_pace(cfg, path):
    data = apply_fitted_pace(cfg, path)
    low, high = cfg.pace_extra_delay_steps
    if not (isinstance(low, int) and isinstance(high, int) and 0 <= low <= high):
        raise ValueError('Invalid additive PACE delay range')
    for name, actuator in cfg.scene.robot.actuators.items():
        actuator.max_delay = data['joints'][name]['command_delay_steps'] + high
    return data


def delay_randomization_contract(cfg):
    shared = cfg.pace_randomization_profile == 'v6'
    contract = dict(
        mode='fitted_plus_extra', extra_delay_steps=list(cfg.pace_extra_delay_steps),
        distribution='discrete_uniform', shared_across_joints=shared,
        resample='episode_reset', physics_dt=cfg.sim.dt,
        hardware_adds_delay=False,
    )
    if cfg.sim.dt == .001 and cfg.pace_extra_delay_steps == (0, 20):
        contract.update(distribution='uniform_with_ankle_pairs', paired_ankle_difference_ms=10,
                        ankle_pair_fraction_of_first_straight=.5)
    if not shared:
        contract['independent_groups'] = True
        contract['groups'] = {key: ['joint_'+name for name in names]
                             for key, names in delay_groups(cfg.pace_randomization_profile).items()}
    return contract


def zero_bias_contract(other_joint_bias_deg=None, *, j6_only=False):
    contract = dict(joints=['joint_L5','joint_R5'], range_rad=[-0.05,0.05],
        distribution='uniform', independent_per_joint=True, resample='episode_reset',
        observation='q_physical_plus_bias', target='q_encoder_minus_bias',
        critic='physical_unbiased', pace_internal_encoder_bias=0., hardware_adds_bias=False)
    if other_joint_bias_deg is not None:
        limit = math.radians(other_joint_bias_deg)
        if j6_only:
            return dict(contract, joints=['joint_L6','joint_R6'], range_rad=[-limit,limit])
        contract['additional_joints'] = [f'joint_{side}{i}' for side in 'LR' for i in (1, 2, 3, 4, 6)]
        contract['additional_range_rad'] = [-limit, limit]
    return contract


def verify_objectives(cfg, other_joint_bias_deg=None, *, j6_only=False):
    """Allow paired zero bias and, when selected, the two contact friction ranges."""
    assert cfg.events.joint_zero_bias.to_dict()==zero_bias_event(other_joint_bias_deg, j6_only=j6_only).to_dict()
    assert cfg.actions.JointPositionAction.class_type is ZeroBiasJointPositionAction
    assert cfg.observations.policy.joint_pos_rel.func is joint_pos_rel_biased
    normalized=cfg.copy();reference=W1196V2EnvCfg()
    delattr(normalized.events,'joint_zero_bias')
    normalized.actions.JointPositionAction.class_type=reference.actions.JointPositionAction.class_type
    normalized.observations.policy.joint_pos_rel.func=reference.observations.policy.joint_pos_rel.func
    delay_groups(cfg.pace_randomization_profile)
    if cfg.pace_randomization_profile in ('colleague', 'per_joint'):
        for field in ('static_friction_range', 'dynamic_friction_range'):
            assert cfg.events.physics_material.params[field] == (0.1, 1.3)
            normalized.events.physics_material.params[field] = reference.events.physics_material.params[field]
    return verify_v2(normalized)
