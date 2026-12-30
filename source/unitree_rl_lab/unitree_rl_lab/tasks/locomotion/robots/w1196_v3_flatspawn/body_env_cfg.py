"""V3 fresh run: flat standing first, flat starts and complete up/down traversals."""
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainGeneratorCfg, MeshPlaneTerrainCfg
from isaaclab.managers import RewardTermCfg as RewTerm, CurriculumTermCfg as CurrTerm, TerminationTermCfg as DoneTerm, SceneEntityCfg
from isaaclab.envs import mdp as core
from ..w1196_v2.body_env_cfg import W1196V2EnvCfg
from .terrain import FlatStartRidgeCfg
from . import mdp


def feet():
    return SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True)


def contacts():
    return SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True)


@configclass
class W1196V3FlatSpawnEnvCfg(W1196V2EnvCfg):
    command_threshold: float = 1e-6
    stop_transition_time: float = 0.6

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 30.
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=42, size=(14., 8.), border_width=20., num_rows=10, num_cols=20,
            use_cache=False, curriculum=True,
            sub_terrains={"flat": MeshPlaneTerrainCfg(proportion=0.5), "ridge": FlatStartRidgeCfg(proportion=0.5)},
        )
        self.scene.terrain.max_init_terrain_level = 0
        self.events.reset_base.func = mdp.reset_flat_start
        self.events.reset_base.params = {}
        self.events.reset_robot_joints.func = mdp.reset_joints_gentle
        self.events.reset_robot_joints.params = {}
        self.events.push_robot.func = mdp.delayed_push
        self.events.push_robot.params = {}
        self.events.push_robot.interval_range_s = (6., 10.)
        # Materials, mass variation and all original actuator parameters are retained.
        self.commands.base_velocity = mdp.FlatStartVelocityCommandCfg(
            asset_name="robot", resampling_time_range=(3., 6.), rel_standing_envs=0.35,
            rel_heading_envs=0., heading_command=False, debug_vis=False,
            ranges=mdp.FlatStartVelocityCommandCfg.Ranges(lin_vel_x=(-.3,.5), lin_vel_y=(-.3,.3), ang_vel_z=(-1.,1.)),
        )
        self.curriculum.lin_vel_cmd_levels = None
        self.curriculum.ang_vel_cmd_levels = None
        self.curriculum.flat_start_terrain = CurrTerm(func=mdp.terrain_curriculum)
        self.terminations.course_complete = DoneTerm(func=mdp.course_complete, time_out=True)
        self.terminations.tile_boundary = DoneTerm(func=mdp.tile_boundary)
        for group in (self.observations.policy, self.observations.critic):
            group.gait_phase.func = mdp.continuous_phase
            group.gait_phase.params = {}
        self.rewards.track_lin_vel_xy = RewTerm(func=mdp.tracking_xy, weight=1.5)
        self.rewards.track_ang_vel_z = RewTerm(func=mdp.tracking_yaw, weight=1.)
        # No full-joint standing L1 term. Height/posture remain active in every mode.
        self.rewards.base_height = RewTerm(func=mdp.posture_quality, weight=0.8, params={"asset_cfg":feet()})
        self.rewards.standing_quality = RewTerm(func=mdp.standing_quality, weight=2., params={"asset_cfg":feet(), "sensor_cfg":contacts()})
        self.rewards.gait = RewTerm(func=mdp.gated_gait, weight=.3, params={"asset_cfg":feet(), "sensor_cfg":contacts()})
        self.rewards.feet_clearance = RewTerm(func=mdp.swing_clearance, weight=.15, params={"asset_cfg":feet()})
        self.rewards.feet_flat = None  # World-flat feet conflict with the future inclined surface.
        self.rewards.joint_deviation_legs.weight = -.05
        self.rewards.joint_deviation_hip_yaw.weight = -.03
        self.rewards.feet_x_distance.weight = -.3
        self.rewards.feet_y_distance.weight = -.5
        self.rewards.action_size = RewTerm(func=mdp.action_size, weight=-.05)
        # RewardManager scales by dt=.02: a genuine fall costs 4 once; timeouts do not.
        self.rewards.fall = RewTerm(func=core.is_terminated, weight=-200.)
