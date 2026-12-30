import gymnasium as gym

gym.register(
    id="Unitree-W1196-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:W1196EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:W1196PlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:W1196PPORunnerCfg",
    },
)
