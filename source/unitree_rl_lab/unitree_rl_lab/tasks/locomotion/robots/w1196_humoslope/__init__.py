"""Register tasks without importing Isaac modules before AppLauncher."""
import gymnasium as gym

for stage in (1, 2):
    gym.register(id=f'Unitree-W1196-HumoSlope-Stage{stage}',
        entry_point=f'{__name__}.env:HumoSlopeEnv', disable_env_checker=True,
        kwargs={'env_cfg_entry_point': f'{__name__}.body_env_cfg:HumoSlopeStage{stage}Cfg',
                'rsl_rl_cfg_entry_point': f'{__name__}.agents:HumoSlopePPORunnerCfg'})
