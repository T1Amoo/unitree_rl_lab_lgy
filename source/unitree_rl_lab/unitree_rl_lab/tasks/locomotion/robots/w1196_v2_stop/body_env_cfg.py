"""Continue V2 with zero-command standing; actuator and observation shapes unchanged."""

from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass
from ..w1196_v2.body_env_cfg import BodyRewardsCfg, W1196V2EnvCfg
from . import rewards


@configclass
class V2StopRewardsCfg(BodyRewardsCfg):
    standing_joint_pos = RewTerm(func=rewards.standing_joint_pos_l1, weight=-1.0)
    standing_joint_vel = RewTerm(func=rewards.standing_joint_vel_l2, weight=-0.02)
    standing_feet_contact = RewTerm(
        func=rewards.standing_feet_contact,
        weight=0.5,
        params={"sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True,
        )},
    )


@configclass
class W1196V2StopEnvCfg(W1196V2EnvCfg):
    command_threshold: float = 1e-6
    stop_transition_time: float = 1.2
    rewards: V2StopRewardsCfg = V2StopRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.resampling_time_range = (3.0, 6.0)
        self.commands.base_velocity.rel_standing_envs = 0.35
        self.rewards.base_height.func = rewards.moving_base_height_l2
        transition = {
            "command_threshold": self.command_threshold,
            "stop_transition_time": self.stop_transition_time,
        }
        for group in (self.observations.policy, self.observations.critic):
            group.gait_phase.params.update(gate_by_cmd=True, **transition)
        for name in ("gait", "feet_clearance"):
            getattr(self.rewards, name).params.update(moving_only=True, **transition)
        for name in ("base_height", "standing_joint_pos", "standing_joint_vel", "standing_feet_contact"):
            getattr(self.rewards, name).params.update(**transition)


@configclass
class W1196V2StopPlayEnvCfg(W1196V2StopEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 5
