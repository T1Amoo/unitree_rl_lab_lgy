"""W1196 on the original Unitree G1 velocity MDP, with robot-specific selectors.

V1 intentionally inherits the standard rewards, flat terrain, observation history,
curriculum, randomization and PPO. No dependency on legs_rl_lab is required.
"""

import importlib

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from unitree_rl_lab.assets.robots.w1196.w1196_cfg import W1196_CFG, W1196_NOMINAL_BASE_HEIGHT

_standard = importlib.import_module("unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg")


@configclass
class W1196EnvCfg(_standard.RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = W1196_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base/base"
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/base/.*"
        for name in ("add_base_mass", "base_external_force_torque"):
            getattr(self.events, name).params["asset_cfg"] = SceneEntityCfg("robot", body_names="base")

        # Twelve leg joints: this robot has no arms or waist joints.
        self.rewards.joint_deviation_arms = None
        self.rewards.joint_deviation_waists = None
        self.rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=["joint_[RL]2", "joint_[RL]3"]
        )
        for name in ("gait", "feet_slide", "feet_clearance"):
            params = getattr(self.rewards, name).params
            for key in ("asset_cfg", "sensor_cfg"):
                if key in params:
                    entity = "robot" if key == "asset_cfg" else "contact_forces"
                    params[key] = SceneEntityCfg(entity, body_names=["Link_R6", "Link_L6"], preserve_order=True)
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["(?!Link_[RL]6$).*"]
        )
        self.rewards.base_height.params["target_height"] = W1196_NOMINAL_BASE_HEIGHT

        # User-specified feasible forward/backward envelope; keep Unitree's curriculum.
        self.commands.base_velocity.limit_ranges.lin_vel_x = (-0.3, 0.5)
        self.commands.base_velocity.debug_vis = False
        # Avoid remote visual downloads in headless training (physics is unchanged).
        self.scene.terrain.visual_material = None
        self.scene.sky_light.spawn.texture_file = None


@configclass
class W1196PlayEnvCfg(W1196EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
