import gymnasium as gym

gym.register(id='Unitree-W1196-Velocity-V5-PACE-DC',
    entry_point=f'{__name__}.env:W1196V5Env',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.body_env_cfg:W1196V5EnvCfg',
            'rsl_rl_cfg_entry_point':f'{__name__}.agents:W1196V5PPORunnerCfg'})
