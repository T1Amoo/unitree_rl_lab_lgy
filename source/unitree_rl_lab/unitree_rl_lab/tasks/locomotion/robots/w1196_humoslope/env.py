"""Keep V8 PACE resets and isolate per-episode HumoSlope state."""
from ..w1196_v6.env import W1196V6Env


class HumoSlopeEnv(W1196V6Env):
    def _reset_idx(self, env_ids):
        robot = self.scene['robot']
        if not hasattr(self, '_hs_terminal_position'):
            self._hs_terminal_position = robot.data.root_pos_w.clone()
            self._hs_terminal_velocity = robot.data.root_lin_vel_w.clone()
        # Evaluation must use the terminal pose, not the automatic respawn pose.
        self._hs_terminal_position[env_ids] = robot.data.root_pos_w[env_ids]
        self._hs_terminal_velocity[env_ids] = robot.data.root_lin_vel_w[env_ids]
        super()._reset_idx(env_ids)
        self._hs_cache = None
        # Mass randomization ran in super(). Use current masses, not nominal data.
        self._hs_masses = self.scene['robot'].root_physx_view.get_masses().to(self.device)
        if hasattr(self, '_hs_age'):
            self._hs_age[env_ids] = 0
            self._hs_acc[env_ids] = 0
            self._hs_requested[env_ids] = 0
            self._hs_progress[env_ids] = 0
            self._hs_traverse[env_ids] = 0
