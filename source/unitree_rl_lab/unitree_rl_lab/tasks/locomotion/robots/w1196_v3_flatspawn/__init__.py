"""Fresh W1196 standing and ramp traversal curriculum."""
import gymnasium as gym

gym.register(
    id="Unitree-W1196-Velocity-V3-FlatSpawn",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.body_env_cfg:W1196V3FlatSpawnEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.body_env_cfg:W1196V3FlatSpawnEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:W1196V3FlatSpawnPPORunnerCfg",
    },
)
