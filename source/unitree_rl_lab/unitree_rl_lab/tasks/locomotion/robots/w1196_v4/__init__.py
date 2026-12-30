import gymnasium as gym

gym.register(id='Unitree-W1196-Velocity-V4-PACE',entry_point='isaaclab.envs:ManagerBasedRLEnv',
    disable_env_checker=True,kwargs={
        'env_cfg_entry_point':f'{__name__}.body_env_cfg:W1196V4EnvCfg',
        'rsl_rl_cfg_entry_point':f'{__name__}.agents:W1196V4PPORunnerCfg'})
