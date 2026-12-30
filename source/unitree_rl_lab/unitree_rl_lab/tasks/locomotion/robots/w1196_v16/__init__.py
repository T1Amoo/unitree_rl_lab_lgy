"""Phase-free low-speed locomotion and reactive balance on flat ground."""
import gymnasium as gym

gym.register(
    id='Unitree-W1196-LowSpeed-V16-PACE-DC',
    entry_point='unitree_rl_lab.tasks.locomotion.robots.w1196_v6.env:W1196V6Env',
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': f'{__name__}.configuration:W1196V16EnvCfg',
        'rsl_rl_cfg_entry_point': f'{__name__}.configuration:W1196V16RunnerCfg',
    },
)
