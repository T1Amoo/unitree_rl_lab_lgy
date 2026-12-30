"""Produce a reproducible R1 report after parameter selection and held-out replay."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load(path):
    return json.loads(Path(path).read_text())


def main(root):
    root = Path(root)
    final = root / 'final_parameters'
    selection = load(final / 'final_selection.json')
    parameters = load(final / 'pace_parameters.json')
    assert hashlib.sha256((final / 'pace_parameters.json').read_bytes()).hexdigest() == selection['parameters_sha256']
    validation_path = root / 'final_validation/validation.json'
    assert hashlib.sha256(validation_path.read_bytes()).hexdigest() == selection['validation_sha256']
    validation = load(validation_path)
    fit = load(root / 'r1_weighted_cv/fitting/fit_summary.json')
    cv = load(root / 'r1_weighted_cv/fitting/weighted_cv.json')
    bound = selection['chosen_viscous_upper']
    case = next(i for i, c in enumerate(fit['cases']) if c['fold'] == 'all_fit' and c['viscous_upper'] == bound)
    chosen = fit['variants'][f'visc{bound}']
    assert chosen['sha256'] == selection['parameters_sha256']
    train_rows = [dict(name=e['name'], origin=e['origin'], group=e['group'], wave=e['wave'],
                      rmse_deg=fit['per_record_weighted_rmse_deg'][case][i],
                      objective_weight=fit['cases'][case]['train_weights'][i],
                      priority_final_2hz=e.get('priority_final_2hz', False),
                      low_motion_weighting=e.get('low_motion_weighting'))
                  for i, e in enumerate(fit['entries'])]
    val_rows = [dict(name=r['entry']['name'], origin=r['entry']['origin'],
                    previous_rmse_deg=float(np.rad2deg(r['old_rmse_rad'])),
                    selected_rmse_deg=float(np.rad2deg(r['new_rmse_rad'])))
                for r in validation['records'] if r['entry']['joint'] == 'R1']
    result = dict(parameters_sha256=selection['parameters_sha256'], R1=parameters['joints']['R1'],
                  selected_bound=bound, frequency_cv=cv['bounds'],
                  weighted_fit_rmse_deg=chosen['best_training_rmse_deg'],
                  fit_records=train_rows, validation_records=val_rows,
                  all_joint_validation=dict(zip(validation['joint_order'], validation['final_rmse_deg'])),
                  accepted_for_training=selection['accepted_for_training'],
                  strict_no_regression=selection['strict_no_regression'],
                  limitations=selection['limitations'])
    (root / 'R1最终拟合分析.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    p = result['R1']
    lines = [
        'R1 最终拟合与 V8 参数说明', '',
        f"选中黏性摩擦搜索上限：{bound}；R1 参数 SHA-256 所属文件：{selection['parameters_sha256']}",
        f"armature = {p['armature']:.9g} kg m²",
        f"黏性摩擦 = {p['viscous_friction']:.9g} Nm/(rad/s)",
        f"共用静/动摩擦系数 = {p['static_dynamic_friction']:.9g}（PhysX 关节摩擦系数，不是已测摩擦力矩）",
        f"命令延迟 = {p['command_delay_steps']} × 5 ms = {p['command_delay_seconds'] * 1000:g} ms",
        f"加权拟合 RMSE = {result['weighted_fit_rmse_deg']:.4f}°", '',
        '选择依据：仅使用拟合集频段交叉验证，上限 3 与 6 在 2% 内相当时选较窄上限 3。',
        '2 Hz 内最后两条记录占 70%；其余 2 Hz 记录共占 30%。',
        '最后两条记录内，IMU 角速度 RMS 较低的完整周期窗口按 4 倍权重计算；其余有效样本保留。',
        '第二条中断记录使用 [0, 16.5 s] 有效前缀；原始文件保持 aborted，不伪装成完整记录。',
        '所有 22 条有效拟合记录参与；第七组和新 2.3 Hz 记录不进入参数优化。',
        '原第七组此前已用于旧模型评估，是保留集复验；新 2.3 Hz 是本次冻结参数后的独立验证。', '',
        '内部频段交叉验证（度）：',
    ]
    for b, c in cv['bounds'].items():
        lines.append(f"  上限 {b}: 加权 {c['weighted_cv_rmse_deg']:.4f}; 各频段 {c['per_fold_deg']}")
    lines += ['', 'R1 保留验证（相同新力矩曲线，旧参数 → 最终参数，度）：']
    for r in val_rows:
        lines.append(f"  {r['origin']}/{r['name']}: {r['previous_rmse_deg']:.4f} → {r['selected_rmse_deg']:.4f}")
    lines += ['', f"全 12 关节严格不退化：{selection['strict_no_regression']}。离线训练准入：{selection['accepted_for_training']}。",
              '以上属于固定基座近似下的系统辨识结果，不能证明真实行走稳定，也不能把拟合摩擦归因于电机本体。',
              'IMU 只用于区分相对晃动；无法辨识手扶的完整外力、平移或各结构变形。',
              '新力矩平台有测功依据；高速衰减、速度端点和理想减速比换算仍包含假设。',
              'V8 保留 V7 奖励、命令、课程和域随机化，恢复对称数据增强与镜像损失。',
              '训练额外随机延迟为每组独立 0–4 个 5 ms 步，叠加每个关节的拟合延迟。',
              '4096 环境、seed 42、从零训练、上限 100000 轮、每 100 轮保存。']
    (root / 'R1最终拟合分析.txt').write_text('\n'.join(lines) + '\n')
    plot(root, fit, validation, case)


def plot(root, fit, validation, case):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    curves = np.load(root / 'r1_weighted_cv/fitting/fit_trajectories.npz')
    val = np.load(root / 'final_validation/trajectories.npz')
    selected = [i for i, e in enumerate(fit['entries']) if e.get('priority_final_2hz')]
    held = [i for i, e in enumerate(validation['records']) if e['entry']['origin'] == 'supplement']
    assert len(selected) == len(held) == 2
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, constrained_layout=True)
    for ax, i in zip(axes[0], selected):
        n = int(curves['lengths'][i]);t = np.arange(n) * .005
        mask = (t >= 5) & (t <= 9)
        for y, label, style in [(curves['target'][i, :, 6], 'Command', ':'),
                                (curves['measured'][i, :, 6], 'Real', '-'),
                                (curves['predicted'][case, i], 'Selected PACE', '--')]:
            ax.plot(t[mask], y[:n][mask], style, label=label, linewidth=1.4)
        for b in fit['entries'][i]['low_motion_weighting']['blocks']:
            if b['upweighted'] and b['start_s'] < 9:
                ax.axvspan(max(5, b['start_s']), min(9, b['start_s'] + 1), color='green', alpha=.1)
        ax.set_title('2 Hz: ' + fit['entries'][i]['name'])
    for ax, i in zip(axes[1], held):
        n = int(val['lengths'][i]);t = np.arange(n) * .005;mask = (t >= 5) & (t <= 9)
        for y, label, style in [(val['target'][i, :, 6], 'Command', ':'),
                                (val['measured'][i, :, 6], 'Real', '-'),
                                (val['predicted'][i, 1], 'Selected PACE', '--'),
                                (val['predicted'][i, 0], 'Previous fit, new curve', '-.')]:
            ax.plot(t[mask], y[:n][mask], style, label=label, linewidth=1.4)
        ax.set_title('Held-out 2.3 Hz: ' + validation['records'][i]['entry']['name'])
    for ax in axes.flat:
        ax.set(xlabel='Time (s)', ylabel='Joint angle (rad)', xlim=(5, 9))
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('R1 replay: selected parameters; green = higher-weight lower-motion intervals')
    fig.savefig(root / 'R1_2Hz_2p3Hz_replay.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--root', type=Path, required=True)
    main(p.parse_args().root)
