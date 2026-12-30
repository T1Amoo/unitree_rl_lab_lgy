import gymnasium as gym

gym.register(
    id='Unitree-W1196-Velocity-V14-PACE-DC',
    entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': f'{__name__}.configuration:W1196V14EnvCfg',
        'rsl_rl_cfg_entry_point': f'{__name__}.configuration:W1196V14PPORunnerCfg',
    },
)

gym.register(
    id='Unitree-W1196-Marching-V14-PACE-DC',
    entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': f'{__name__}.marching:MarchingEnvCfg',
        'rsl_rl_cfg_entry_point': f'{__name__}.configuration:W1196V14PPORunnerCfg',
    },
)
