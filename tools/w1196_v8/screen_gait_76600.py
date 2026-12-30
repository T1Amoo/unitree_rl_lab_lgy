"""Screen existing MuJoCo JSON replays against the historical W1196 standing/walking actor."""
import argparse
import json
import math
import statistics
from pathlib import Path


REFERENCE_SHA = '32be3fe803e03b3fcc122df5eaeafd57870c345afd84c61d5fd9fa7a71027588'
COMMANDS = {'forward_03': (0, .3), 'forward_05': (0, .5), 'reverse': (0, -.3),
            'left': (1, .3), 'right': (1, -.3), 'yaw_left': (2, 1.), 'yaw_right': (2, -1.)}
GROUPS = ('各向速度', '行走姿态', '足距', '启停', '静止', '长直行', '步态改善', '原筛选')
PAIRS = [('forward_03', 'forward_03'), ('forward_05', 'forward_05'), ('reverse', 'reverse'),
         ('left', 'right'), ('right', 'left'), ('yaw_left', 'yaw_right'), ('yaw_right', 'yaw_left')]


def read(path):
    with path.open() as source:
        return json.load(source)


def finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def grade(candidate, ref):
    failed = {key: [] for key in GROUPS}
    incomplete = []
    rows = candidate['tests']
    symmetry, floor = {}, {}
    def check(group, case, metric, ok):
        if not ok:
            failed[group].append(f'{case}/{metric}')

    for name, (axis, target) in COMMANDS.items():
        row, base = rows[name], ref['tests'][name]
        if row['fell'] or min(row['complete_swings']) < 2:
            incomplete.append(f'{name}/fall_or_missing_swings')
            continue
        for i, velocity in enumerate(row['velocity']):
            desired = target if i == axis else 0.
            extra_error = abs(velocity - desired) - abs(base['velocity'][i] - desired)
            check('各向速度', name, ('vx', 'vy', 'wz')[i], extra_error <= (.08 if i == 2 else .03))
        for metric, tolerance in [('rom_deg', 3.), ('mean_deg', 3.)]:
            error = statistics.mean(abs(a-b) for a,b in zip(row[metric], base[metric], strict=True))
            check('行走姿态', name, metric, error <= tolerance)
        for joint in ('joint_L4', 'joint_R4'):
            i = candidate['joints'].index(joint)
            j = ref['joints'].index(joint)
            check('行走姿态', name, joint + '_rom', abs(row['rom_deg'][i]-base['rom_deg'][j]) <= 6.)
        for metric, tolerance in [('stance_knee_mean_deg_LR', 5.), ('swing_height_cm', .5)]:
            check('行走姿态', name, metric, all(finite(a) and abs(a-b) <= tolerance
                  for a,b in zip(row[metric], base[metric], strict=True)))
        for metric in ('width_cm', 'edge_p10_cm'):
            check('足距', name, metric, abs(row[metric]-base[metric]) <= 2.)
        check('静止', name, 'rest', row['stand_pose_deg'] <= max(2., base['stand_pose_deg']+.5)
              and row['stand_both'] >= .95 and row['stand_path_m'] <= max(.02, base['stand_path_m']+.01)
              and row['stand_joint_rms_rad_s'] <= max(.15, base['stand_joint_rms_rad_s']+.05))

    for name,b in ref['transitions'].items():
        row = candidate['transitions'][name]
        if row['fell']:
            incomplete.append(f'{name}/fall')
            continue
        tolerance = .08 if b['command_axis'] == 2 else .03
        check('启停', name, 'release_speed',
              abs(row['pre_release_axis_speed']-b['axis_target']) <= abs(b['pre_release_axis_speed']-b['axis_target'])+tolerance)
        for metric, tol in [('start_max_tilt_deg',3.), ('brake_max_tilt_deg',1.),
                            ('brake_max_distance_cm',3.), ('residual_speed_rms_mps',.03)]:
            check('启停', name, metric, row[metric] <= b[metric]+tol)

    actual = {t['phase_offset_s']:t for t in candidate['cruise_30s']['trials']}
    for b in ref['cruise_30s']['trials']:
        name = str(b['phase_offset_s'])
        t = actual[b['phase_offset_s']]
        if t['fell']:
            incomplete.append(f'cruise_{name}/fall')
            continue
        for metric, tol in [('max_abs_lateral_m', .30), ('max_abs_yaw_deg',3.)]:
            check('长直行',name,metric,t[metric] <= b[metric]+tol)
        for stage, window in b['windows'].items():
            w = t['windows'][stage]
            check('长直行',name,stage+'_speed',abs(w['body_vx_mps']-.5) <= abs(window['body_vx_mps']-.5)+.03)

    if not incomplete:
        for key, result in [('candidate', candidate), ('reference',ref)]:
            records = result['tests']
            l4, r4 = [result['joints'].index(j) for j in ('joint_L4','joint_R4')]
            symmetry[key] = statistics.mean(abs(records[a]['rom_deg'][l4]-records[b]['rom_deg'][r4]) for a,b in PAIRS)
            floor[key] = min(v for name in COMMANDS for v in records[name]['swing_height_cm'])
        check('步态改善','七命令','镜像膝活动幅值或最小离地',
              symmetry['reference']-symmetry['candidate'] >= .8 or floor['candidate']-floor['reference'] >= .3)
    check('原筛选','云端','综合筛选',candidate['selection']['passed'])
    return failed, incomplete, symmetry, floor


def review(directory):
    reference = read(directory/'reference_76600.json')
    if reference['checkpoint_sha256'] != REFERENCE_SHA:
        raise ValueError('reference_76600.json does not match the retained historical policy')
    if len(reference['transitions']) != 36 or len(reference['cruise_30s']['trials']) != 3:
        raise ValueError('reference replay protocol is incomplete')
    result = []
    for path in sorted(directory.glob('model_*.json'), key=lambda p: int(p.stem.split('_')[1])):
        try:
            candidate = read(path)
            if candidate['cruise_screen']['stop_reference_sha256'] != REFERENCE_SHA or candidate['joints'] != reference['joints']:
                raise ValueError('reference or joint order mismatch')
            failed, incomplete, symmetry, floor = grade(candidate, reference)
            result.append(dict(checkpoint=path.stem, sha256=candidate['checkpoint_sha256'],
                               pass_candidate=not incomplete and not any(failed.values()),
                               failed=failed, incomplete=incomplete, mirror_knee_rom_error_deg=symmetry,
                               min_directional_swing_height_cm=floor))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            result.append(dict(checkpoint=path.stem, pass_candidate=False, incomplete=[str(e)]))
    return dict(reference_sha256=REFERENCE_SHA, checked=len(result),
                admitted=[x['checkpoint'] for x in result if x['pass_candidate']], checkpoints=result)


def summary(data):
    text = ['# 第三组 V8 相对历史 76600 的逐点筛选', '',
            f"已读 {data['checked']} 份完整或部分评测。可进入复核的候选为 " + ('、'.join(data['admitted']) or '无') + '。', '',
            '按命令分别比较双向跟速误差（过速、欠速同计）和非命令轴泄漏，新增误差最多 0.03 m/s 或 0.08 rad/s。七条命令均检查 12 关节平均姿态与幅值差 3°、单膝幅值差 6°、支撑膝角差 5°、单脚离地差 0.5 cm、足距和足缘距差 2 cm。', '',
            '36 项启停逐项匹配释放速度误差，起步/停步峰值倾角相对参考最多增加 3°/1°、制动距离 3 cm、残余速度 0.03 m/s。站稳后核对双足承重时间、关节活动、姿态和停稳后的基体路径。30 秒三种相位分别比较早晚稳态的双向速度误差、最大横移和偏航。最新评测原有的 75000 步态、76600 静止与同速制动筛选也须通过。', '',
            '本次建议用两种可见的步态改善作为第二道条件。七条命令的平均镜像膝活动幅值误差至少减少 0.8°，或七命令双足中最低离地高度至少提高 0.3 cm。镜像按直行同段、侧移和转向左右对向配对。超过阈值仅授予候选资格，仍需重放不同随机场景及实机同命令复核。阈值为本次工程选用建议。', '',
            '下表数字为该类未通过的检查项数，零表示该类通过，缺数据单列。', '',
            '| 检查点 | ' + ' | '.join(GROUPS) + ' | 缺数据/摔倒 |',
            '|---|'+'---:|'*(len(GROUPS)+1)]
    for row in data['checkpoints']:
        counts = [str(len(row['failed'][g])) if g in row.get('failed',{}) else '—' for g in GROUPS]
        text.append('| '+' | '.join([row['checkpoint'], *counts, str(len(row['incomplete']))])+' |')
    return '\n'.join(text)+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparisons', type=Path, help='Directory containing reference_76600.json and model_*.json')
    parser.add_argument('--json', type=Path, help='Save per-command failures and checkpoint hashes')
    parser.add_argument('--markdown', type=Path, help='Save the selection table')
    args = parser.parse_args()
    result = review(args.comparisons)
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    if args.markdown:
        args.markdown.write_text(summary(result))
    print(f"{result['checked']} evaluated, admitted: {result['admitted']}")
