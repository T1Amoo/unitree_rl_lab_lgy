import gymnasium as gym

gym.register(id='Unitree-W1196-Standing-V15-PACE-DC', entry_point=f'{__name__}.env:W1196V15Env',
             disable_env_checker=True, kwargs={'env_cfg_entry_point': f'{__name__}.configuration:W1196V15EnvCfg',
             'rsl_rl_cfg_entry_point': f'{__name__}.configuration:W1196V15RunnerCfg'})
