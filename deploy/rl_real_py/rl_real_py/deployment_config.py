"""Shared configuration resolution for the RL node and PD synchronization."""

from pathlib import Path

import yaml
import numpy as np


def load_settings(config_file):
    path = Path(config_file).expanduser().resolve()
    with path.open() as stream:
        cfg = yaml.safe_load(stream)
    roots = (*path.parents, *Path(__file__).resolve().parents)
    root = next((p for p in roots if (p / "source/unitree_rl_lab").is_dir()), None)
    if root is None:
        raise ValueError("找不到 unitree_rl_lab 仓库根目录")
    tasks = {}
    for name, value in cfg['tasks'].items():
        if isinstance(value, dict):
            value = value['path'] if value['enabled'] else None
        tasks[name] = None if value is None else str((root / Path(value).expanduser()).resolve())
    if not tasks.get('walk'):
        raise ValueError('walk must be configured and enabled')
    cfg['tasks'] = tasks
    return cfg, Path(cfg["tasks"]["walk"]), root


def validate_actuators(dep, *, pace_parameters=None):
    """Check hardware PD/limits and, when present, the frozen training dynamics.

    PACE values describe the simulated plant. Validation does not introduce
    friction compensation, inertia compensation, or command delay on hardware.
    """
    if dep.get('format_version') != 2 or dep.get('robot_model') != 'w1196':
        raise ValueError('需要带 robot_model=w1196 的 format_version=2 导出；旧机器人模型不兼容')
    if dep.get('encoder_zero_bias', False):
        raise ValueError('当前部署不添加固定编码器零偏补偿；训练随机化另记元数据')
    names = dep['joint_names']
    expected_names = {f'joint_{side}{i}' for side in 'LR' for i in range(1, 7)}
    if len(names) != 12 or set(names) != expected_names or sorted(dep['joint_ids_map']) != list(range(12)):
        raise ValueError('W1196 requires 12 unique joint names and a complete permutation')
    ankle = np.array([name.endswith('6') for name in names])
    expected = {'stiffness': np.where(ankle, 50., 300.), 'damping': np.where(ankle, 1., 5.),
                'armature': np.where(ankle, .00219, .0509), 'friction': np.where(ankle, 0., .5),
                'dynamic_friction': np.where(ankle, 0., .5), 'viscous_friction': np.where(ankle, .54, 0.)}
    if pace_parameters is not None:
        from .pace_config import load_pace_parameters
        fitted, _ = load_pace_parameters(dep, pace_parameters)
        expected.update(fitted)
    elif (dep.get('pace_parameters_sha256') or dep.get('torque_speed_envelope')
          or any(dep.get('command_delay_steps', {}).values())):
        raise ValueError('PACE dynamics require the matching frozen parameter artifact')
    for key, value in expected.items():
        if np.asarray(dep[key]).shape != (12,) or not np.allclose(dep[key], value, rtol=1e-6, atol=1e-8):
            raise ValueError(f'{key} differs from the approved W1196 actuator contract')
    covered = []
    dc = dep.get('pace_model') == 'official_pace_dc_v0.2.0'
    profile = dep.get('actuator_profile')
    if profile not in (None, 'colleague_nominal_dc_delay_v1'):
        raise ValueError('Unknown actuator profile')
    colleague = profile == 'colleague_nominal_dc_delay_v1'
    if colleague and (pace_parameters is not None or dep.get('pace_model')
                      or dep.get('action_delay') != [1, 5]):
        raise ValueError('Colleague baseline requires its nominal dynamics and 1..5 step training delay')
    if dc and pace_parameters is None:
        raise ValueError('Official PACE DC requires its matching frozen training parameters')
    v14 = dep.get('v14_contract', {})
    j6_only = v14.get('j6_only_zero_bias', False)
    if j6_only and 'encoder_zero_bias_randomization' not in dep:
        raise ValueError('Missing V14 J6-only encoder zero bias training contract')
    if 'encoder_zero_bias_randomization' in dep:
        bias = dep['encoder_zero_bias_randomization']
        if (not dc or bias.get('distribution') != 'uniform'
                or bias.get('independent_per_joint') is not True
                or bias.get('resample') != 'episode_reset'
                or bias.get('observation') != 'q_physical_plus_bias'
                or bias.get('target') != 'q_encoder_minus_bias'
                or bias.get('critic') != 'physical_unbiased'
                or bias.get('pace_internal_encoder_bias') != 0.
                or bias.get('hardware_adds_bias') is not False):
            raise ValueError('Invalid paired encoder zero bias training contract')
        if j6_only:
            limit = np.deg2rad(1.0)
            if (j6_only is not True or v14.get('other_joint_bias_deg') != 1.0
                    or bias.get('joints') != ['joint_L6', 'joint_R6']
                    or bias.get('range_rad') != [-limit, limit]
                    or 'additional_joints' in bias or 'additional_range_rad' in bias):
                raise ValueError('Invalid V14 J6-only encoder zero bias training contract')
        elif bias.get('joints') != ['joint_L5', 'joint_R5'] or bias.get('range_rad') != [-0.05, 0.05]:
            raise ValueError('Invalid paired encoder zero bias training contract')
        elif 'additional_joints' in bias or 'additional_range_rad' in bias:
            additional = [f'joint_{side}{i}' for side in 'LR' for i in (1, 2, 3, 4, 6)]
            trained_ranges = [[-limit, limit] for limit in np.deg2rad([0.5, 1.0])]
            if bias.get('additional_joints') != additional or bias.get('additional_range_rad') not in trained_ranges:
                raise ValueError('Invalid V14 additional joint zero bias training contract')
    extra_range = [0, 0]
    if 'command_delay_randomization' in dep:
        randomization = dep['command_delay_randomization']
        extra_range = randomization.get('extra_delay_steps')
        fine = dep.get('v17_contract', {}).get('millisecond_ankle_pairs', False)
        if fine:
            if (randomization.get('distribution') != 'uniform_with_ankle_pairs'
                    or randomization.get('physics_dt') != .001 or extra_range != [0, 20]
                    or randomization.get('paired_ankle_difference_ms') != 10 or dep['physics_dt'] != .005):
                raise ValueError('Invalid V17 millisecond training delay contract')
            extra_range = [0, 4]  # Compare actuator bounds in exported 5 ms units below.
        if (not dc or randomization.get('mode') != 'fitted_plus_extra'
                or (not fine and randomization.get('distribution') != 'discrete_uniform')
                or randomization.get('resample') != 'episode_reset'
                or randomization.get('hardware_adds_delay') is not False
                or (not fine and randomization.get('physics_dt') != dep['physics_dt'])
                or not isinstance(extra_range, list) or len(extra_range) != 2
                or any(type(v) is not int for v in extra_range)
                or not 0 <= extra_range[0] <= extra_range[1] <= 4):
            raise ValueError('Invalid additive training delay randomization contract')
        if randomization.get('shared_across_joints') is False:
            actuator_groups = {
                'legs': [f'joint_{s}{i}' for s in 'LR' for i in range(1, 6)],
                'ankle_roll': ['joint_L6', 'joint_R6'],
            }
            joint_groups = {name.removeprefix('joint_'): [name] for name in names}
            if (randomization.get('independent_groups') is not True
                    or randomization.get('groups') not in (actuator_groups, joint_groups)):
                raise ValueError('Invalid independent actuator-group delay contract')
        elif (randomization.get('shared_across_joints') is not True
                or 'groups' in randomization or 'independent_groups' in randomization):
            raise ValueError('Invalid shared delay contract')
    for group in dep['actuators'].values():
        ids = np.asarray(group['joint_ids'], dtype=int)
        if np.any(ids < 0) or np.any(ids >= 12):
            raise ValueError('Invalid actuator joint_ids')
        if dc:
            delays=[dep['command_delay_steps'][names[i]] for i in ids]
            if group['torque_model']!='dc_motor' or group['delay']!=[min(delays)+extra_range[0],max(delays)+extra_range[1]]:
                raise ValueError('Official DC model or delay mismatch')
            envelope = dep.get('torque_speed_envelope')
            # load_pace_parameters already checked this envelope against the
            # hash-verified training artifact, including unchanged output caps.
            saturation = ([envelope['groups']['small' if ankle[i] else 'large']['saturation_effort']
                           for i in ids] if envelope else np.where(ankle[ids],5.8,26.))
            if not np.allclose(group['saturation_effort'], saturation, rtol=1e-9, atol=1e-9):
                raise ValueError('DC saturation effort differs from training')
        elif colleague:
            # Describes the colleague's frozen training plant. No artificial delay,
            # friction compensation or DC envelope is added to hardware commands.
            if group['delay'] != [1, 5] or not len(ids):
                raise ValueError('Invalid colleague training delay or empty actuator group')
            if np.all(ankle[ids]):
                if group['torque_model'] != 'ideal_pd' or group['saturation_effort'] is not None:
                    raise ValueError('Colleague ankle roll must use delayed ideal PD')
            elif not np.any(ankle[ids]):
                if group['torque_model'] != 'dc_motor' or not np.allclose(group['saturation_effort'], 26.):
                    raise ValueError('Colleague large motors must use the nominal DC envelope')
            else:
                raise ValueError('Colleague large motors and ankle roll require separate groups')
        elif group['torque_model'] != 'implicit_pd' or group['delay'] != [0, 0] or group['saturation_effort'] is not None:
            raise ValueError('必须保持 implicit_pd、零人工延迟、无 DC 转速包络')
        covered.extend(ids.tolist())
        for key in ('effort_limit', 'effort_limit_sim', 'velocity_limit', 'velocity_limit_sim'):
            expected_value = np.where(ankle[ids], 5.8, 26.) if key.startswith('effort') else np.where(ankle[ids], 29., 6.)
            if np.asarray(group[key]).shape != ids.shape or not np.allclose(group[key], expected_value):
                raise ValueError(f'{key} differs from the approved actuator contract')
    if sorted(covered) != list(range(12)):
        raise ValueError('Actuators must cover each joint exactly once')


def check_multi_pd(cfg):
    """驱动只设一次 PD；按关节名核对启用的模型，禁止带着旧 PD 切模型。"""
    baseline = None
    for name, path in cfg["tasks"].items():
        if path is None:
            continue
        with (Path(path) / "params/deploy.yaml").open() as stream:
            dep = yaml.safe_load(stream)
        pace_path = Path(path) / 'pace_parameters.json' if dep.get('pace_parameters_sha256') else None
        validate_actuators(dep, pace_parameters=pace_path)
        sdk = dep["joint_names"]
        if len(sdk) != 12 or len(set(sdk)) != 12:
            raise ValueError(f"{name} 必须包含 12 个唯一关节")
        order = [sdk.index("joint_" + n) for n in cfg["joint_index_in_real"]]
        values = np.r_[np.asarray(dep["stiffness"])[order], np.asarray(dep["damping"])[order], dep["step_dt"]]
        if not np.isfinite(values).all() or np.any(values < 0) or dep["step_dt"] <= 0:
            raise ValueError(f"{name} PD / step_dt 无效")
        if baseline is not None and not np.array_equal(values, baseline):
            raise ValueError(f"{name} 的 PD 或策略周期不同，不能共用驱动切换")
        baseline = values
