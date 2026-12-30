import gymnasium as gym

gym.register(
    id="Unitree-W1196-Marching-V17-PACE-DC",
    entry_point=f"{__name__}.marching:PairedEpisodeEnv",
    disable_env_checker=True,
)
