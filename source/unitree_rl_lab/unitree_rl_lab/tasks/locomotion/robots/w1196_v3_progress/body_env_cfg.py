from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm,ObservationTermCfg as ObsTerm
from ..w1196_v3_flatspawn.body_env_cfg import W1196V3FlatSpawnEnvCfg
from . import mdp


@configclass
class W1196V3ProgressEnvCfg(W1196V3FlatSpawnEnvCfg):
    standing_gate_file: str=''
    standing_gate_run_id: str=''
    standing_gate_source_id: str=''
    standing_gate_max_age_updates: int=2000

    def __post_init__(self):
        super().__post_init__()
        old=self.commands.base_velocity
        self.commands.base_velocity=old.replace(class_type=mdp.ProgressVelocityCommand)
        self.events.reset_base.func=mdp.reset_progress
        self.curriculum.flat_start_terrain.func=mdp.terrain_curriculum
        self.terminations.course_complete.func=mdp.course_complete
        self.rewards.track_lin_vel_xy.func=mdp.tracking_xy
        self.rewards.track_ang_vel_z.func=mdp.tracking_yaw
        self.rewards.signed_course_progress=RewTerm(func=mdp.signed_course_progress,weight=.25)
        self.observations.critic.history_length=None
        for term in vars(self.observations.critic).values():
            if isinstance(term,ObsTerm):term.history_length=15
        self.observations.critic.motion_window=ObsTerm(func=mdp.motion_window_observation,history_length=0)
