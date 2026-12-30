"""Replace instantaneous sole loading with independent, sustained midstance scores."""
import torch

from isaaclab.managers import RewardTermCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v10.running_math import duty_from_command
from w1196_v13.sole_penalty import cost_per_foot
from w1196_v13.sole_load import HalfSoleLoad, SIDES
from w1196_v13.step_load_math import (
    COVERAGE_SHARE, EXPIRY_CYCLES, FULL_SHARE, MAX_STANCE, MIN_LOAD_BW, MIN_REGION_N,
    MIN_STANCE, MIN_SWING_S, StepLoadHistory,
)


WEIGHT = .40


class StepSoleLoad(HalfSoleLoad):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.history = StepLoadHistory(env.num_envs, env.device, env.step_dt, env.cfg.gait.period)

    def reset(self, env_ids=None):
        self.history.reset(env_ids)

    def __call__(self, env, sensor_cfg):
        term = env.command_manager.get_term('base_velocity')
        cmd = term.command
        forward = (cmd[:, 0] >= .10) & (cmd[:, 1].abs() < .05) & (cmd[:, 2].abs() < .10)
        contact = env.scene.sensors[sensor_cfg.name].data
        ids = sensor_cfg.body_ids
        return self.history.update(
            self.read(env), contact.current_contact_time[:, ids], contact.last_contact_time[:, ids],
            contact.last_air_time[:, ids], env.cfg.gait.period * duty_from_command(cmd), term.weight_N, forward,
        )


class LoadedFootDeficit(HalfSoleLoad):
    def __call__(self, env, sensor_cfg):
        command = env.command_manager.get_term('base_velocity')
        state = env.scene.sensors[sensor_cfg.name].data
        ids = sensor_cfg.body_ids
        cost = cost_per_foot(self.read(env), state.current_contact_time[:, ids],
                             state.last_contact_time[:, ids], env.cfg.gait.period * duty_from_command(command.command),
                             command.weight_N)
        return cost.sum(dim=1)


def configure(cfg, contract):
    # Reuse the original region sensor layout, data order, and contact filtering.
    previous = cfg.rewards.midstance_sole_load
    assert previous.func is HalfSoleLoad
    cfg.rewards.midstance_sole_load = RewardTermCfg(func=StepSoleLoad, weight=WEIGHT, params=previous.params)
    contract['midstance_sole_load'] = dict(
        weight=WEIGHT, ground_filter=contract['midstance_sole_load']['ground_filter'],
        lateral_center_exclusion_m=.002, fore_aft_midpoint_m=.0565, fore_aft_center_exclusion_m=.003,
        min_half_load_N=MIN_REGION_N, min_foot_weight_fraction=MIN_LOAD_BW,
        soft_weakest_half_target=FULL_SHARE, all_half_coverage_target=COVERAGE_SHARE,
        continuous_and_coverage_weights=[.65, .35], phase_window=[.25, .75], clock='actual per-foot contact duration at liftoff',
        prior_air_min_s=MIN_SWING_S, stance_duration_relative_to_planned=[MIN_STANCE, MAX_STANCE],
        step_validity_periods=EXPIRY_CYCLES, straight_forward=[.10,.05,.10],
        aggregation='Mean midstance quality for each completed stance; half mean plus half weaker foot at fixed rate',
    )


@torch.no_grad()
def verify(env):
    cfg = env.reward_manager.get_term_cfg('midstance_sole_load')
    assert cfg.weight == WEIGHT and isinstance(cfg.func, StepSoleLoad)
    sensor_cfg = cfg.params['sensor_cfg']
    sensor = env.scene.sensors[sensor_cfg.name]
    names = sensor.body_names[sensor_cfg.body_ids] if isinstance(sensor_cfg.body_ids, slice) else [
        sensor.body_names[i] for i in sensor_cfg.body_ids]
    assert names == ['Link_' + side + '6' for side in SIDES]
    assert sensor.data.last_contact_time is not None and sensor.data.last_air_time is not None
    from w1196_v13.test_step_load import verify_sequences
    result = verify_sequences(env.device)
    assert torch.isfinite(cfg.func(env, sensor_cfg)).all()
    cfg.func.reset()
    return dict(foot_order=names, weight=WEIGHT, **result)
