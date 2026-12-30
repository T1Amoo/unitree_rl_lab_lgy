import gymnasium as gym

gym.register(id='Unitree-W1196-Velocity-V8-PACE-DC',
    entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',
    disable_env_checker=True,
    kwargs={'env_cfg_entry_point': f'{__name__}.body_env_cfg:W1196V8EnvCfg',
            'rsl_rl_cfg_entry_point': f'{__name__}.agents:W1196V8PPORunnerCfg'})
