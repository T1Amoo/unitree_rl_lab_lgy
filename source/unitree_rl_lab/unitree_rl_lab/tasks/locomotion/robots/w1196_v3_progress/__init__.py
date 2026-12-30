import gymnasium as gym

gym.register(id='Unitree-W1196-Velocity-V3-Progress',entry_point='isaaclab.envs:ManagerBasedRLEnv',disable_env_checker=True,
             kwargs={'env_cfg_entry_point':f'{__name__}.body_env_cfg:W1196V3ProgressEnvCfg',
                     'play_env_cfg_entry_point':f'{__name__}.body_env_cfg:W1196V3ProgressEnvCfg',
                     'rsl_rl_cfg_entry_point':f'{__name__}.agents:W1196V3ProgressPPORunnerCfg'})
