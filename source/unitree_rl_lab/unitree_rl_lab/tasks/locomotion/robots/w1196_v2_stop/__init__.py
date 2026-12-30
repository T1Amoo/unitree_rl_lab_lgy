"""V2 continuation with the colleague's soft stop objectives."""

import gymnasium as gym

gym.register(
    id="Unitree-W1196-Velocity-V2-Stop",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.body_env_cfg:W1196V2StopEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.body_env_cfg:W1196V2StopPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.robots.w1196_v2.agents:W1196V2PPORunnerCfg",
    },
)
