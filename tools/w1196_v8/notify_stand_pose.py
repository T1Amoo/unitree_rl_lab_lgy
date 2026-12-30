"""Summarize matched cloud MuJoCo trials and notify the operator on this Linux desktop."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess


TRIALS = (
    ("forward_03", "前进 +0.3", 0),
    ("forward_05", "前进 +0.5", 0),
    ("reverse", "后退 −0.3", 0),
    ("left", "左移 +0.3", 1),
    ("right", "右移 −0.3", 1),
    ("yaw_left", "左转 +1.0", 2),
    ("yaw_right", "右转 −1.0", 2),
)


def show(value, decimals):
    return "—" if value is None else f"{value:.{decimals}f}"


def summarize(step, data, baseline, previous_step, previous, baseline_step=75000):
    title = f"W1196 V8 平地单策略 · {step} 轮"
    lines = [f"# {title}", "", "相同平地 MuJoCo 回放。前后及侧向速度单位为 m/s，转向速度单位为 rad/s。"
             "膝摆幅取实际角度 P90 减 P10，再计算左右差的绝对值。", "",
             f"| 命令 | 基线 {baseline_step} 实速 | 上次实速（{previous_step}） | 本轮实速 | 本轮主轴速度 RMSE | {baseline_step} 膝摆幅差 ° | 本轮膝摆幅差 ° | 松杆后姿态 RMSE ° | 跌倒 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    speeds = {}
    poses = []
    for key, name, axis in TRIALS:
        trial = data[key]
        current = trial.get("movement", {})
        parent = baseline[key].get("movement", {})
        prior = previous[key].get("movement", {})
        def speed(metrics):
            return metrics.get("velocity_xy_yaw", [None]*3)[axis]
        speeds[key] = show(speed(current), 3)
        pose = trial.get("settled_zero", {}).get("pose_rmse_deg")
        if pose is not None:
            poses.append(pose)
        values = [show(speed(parent), 3), show(speed(prior), 3), speeds[key],
                  show(current.get("xy_yaw_rmse", [None]*3)[axis], 3),
                  show(parent.get("knee_amplitude_difference_deg"), 2),
                  show(current.get("knee_amplitude_difference_deg"), 2), show(pose, 2)]
        lines.append("| " + " | ".join([name, *values, "是" if trial["fell"] else "否"]) + " |")
    falls = sum(t["fell"] for t in data.values())
    pose_median = statistics.median(poses) if poses else None
    summary = (f"前进 +0.5 实速 {speeds['forward_05']}，后退 −0.3 实速 {speeds['reverse']} m/s。"
               f"松杆后姿态 RMSE 中位数 {show(pose_median, 2)}°（{len(poses)}/7 段有稳态数据），跌倒 {falls}/7。")
    forward_before = baseline["forward_05"].get("movement", {}).get("inclination_rms_deg")
    forward_now = data["forward_05"].get("movement", {}).get("inclination_rms_deg")
    summary += (f" 全速前进机身倾斜角 RMS 从 {show(forward_before, 2)}° 到 {show(forward_now, 2)}°。")
    forward = data["forward_05"].get("movement", {})
    prior_forward = baseline["forward_05"].get("movement", {})
    gap = "sole_projected_gap_p10_cm"
    if gap in forward and gap in prior_forward:
        summary += (f" 全速前进足底内缘间隙 P10 从 {prior_forward[gap]:.1f} 到 {forward[gap]:.1f} cm。")
        lines.extend(["", "| 命令 | 基线足部中心距中位数 cm | 本轮足部中心距中位数 cm | 基线足底内缘间隙 P10 cm | 本轮足底内缘间隙 P10 cm |",
                      "|---|---:|---:|---:|---:|"])
        for key, name, _ in TRIALS:
            baseline_walk = baseline[key].get("movement", {})
            walk = data[key].get("movement", {})
            fields = ("foot_link_width_median_cm", gap)
            values = [show(row.get(field), 1) for field in fields for row in (baseline_walk, walk)]
            lines.append("| " + " | ".join([name, *values]) + " |")
    lines.extend(["", summary, "", "每组先零命令 3 秒、给命令 6 秒、松杆 6 秒。"
                  "行走与站立各取 3 秒统计，姿态误差覆盖 12 个实际关节。", "",
                  f"[完整指标与相对 {baseline_step} 的变化](gait_comparisons/model_{step}.json)"])
    return title, summary, "\n".join(lines) + "\n"


def main(report):
    metrics = report / "gait_comparisons"
    baselines = list(metrics.glob("baseline_*.json"))
    if not baselines:
        return
    if len(baselines) != 1:
        raise ValueError("Expected one baseline in " + str(metrics))
    baseline_step = int(baselines[0].stem.split("_")[-1])
    baseline_data = json.loads(baselines[0].read_text())
    parent = baseline_data["trials"]
    steps = sorted(int(path.stem.removeprefix("model_")) for path in metrics.glob("model_*.json"))
    previous_step, previous = baseline_step, parent
    for step in steps:
        data = json.loads((metrics / f"model_{step}.json").read_text())
        trial = data["trials"]
        mark = report / f".notified_{step}"
        if not mark.exists():
            title, summary, body = summarize(step, trial, parent, previous_step, previous, baseline_step)
            if "standing_push_tests" in data:
                def recovery_score(metrics):
                    trials = [v for v in metrics.values() if v["force_N"] > 0]
                    passed = sum(not t["fell"] and t["recovery_s"] is not None for t in trials)
                    return f"{passed}/{len(trials)}"
                pushes = f"扰动后恢复，基线 {recovery_score(baseline_data['standing_push_tests'])}，本轮 {recovery_score(data['standing_push_tests'])}。"
                body += "\n" + pushes + "\n"
                summary += pushes
            if 'recovery_trials' in data:
                counts = data['recovery_trials']['counts']
                parent_counts = baseline_data['recovery_trials']['counts']
                for key, label, n in [('quiet_no_step','无推站定',20),('light_recovery_no_step','轻推原地恢复',20),
                                      ('critical_recovery','临界后推恢复',20),('critical_step_and_recovery','临界后推补步后站稳',20),
                                      ('restart_after_recovery','推后再起走',4)]:
                    row = f"{label}，76600 为 {parent_counts[key]}/{n}，本轮 {counts[key]}/{n}。"
                    body += "\n" + row + "\n"
                    if key == 'critical_step_and_recovery':
                        summary += row
            if 'standing_velocity_kicks' in data:
                before = baseline_data['standing_velocity_kicks']
                now = data['standing_velocity_kicks']
                for key, label in [('survived', '存活'), ('directional_step', '一秒内定向落脚'),
                                   ('step_and_settled', '定向落脚后站稳')]:
                    note = f"静止速度冲击后{label}，{baseline_step} 为 {before[key]}/{before['n']}，本轮 {now[key]}/{now['n']}。"
                    body += "\n" + note + "\n"
                    if key == 'step_and_settled':
                        summary += note
            if 'pull_trials' in data:
                trials=data['pull_trials']
                parent_pull=baseline_data['pull_trials']
                for key,total,label in (
                        ('directional_step_during_force','hard_n','持续水平拉力期间完成定向换脚'),
                        ('directional_step_and_final_stance','hard_n','受力时换脚且撤力后收回默认站姿'),
                        ('control_still_and_default','control_n','轻推或无推时双脚承重并保持默认站姿'),
                        ('moving_survived','moving_n','有行走命令受扰后全程存活')):
                    line=f"{label}，76600 为 {parent_pull[key]}/{parent_pull[total]}，本轮 {trials[key]}/{trials[total]}。"
                    body += "\n"+line+"\n"
                    if key=='directional_step_and_final_stance':
                        summary += line
                body += "\n有扰行走在撤力后最后 1 秒的主命令轴上比较实际速度与跟踪 RMSE。\n"
                for trial, parent_trial in zip(trials['moving'],parent_pull['moving']):
                    cmd=trial['command']
                    assert cmd==parent_trial['command']
                    axis=max(range(3),key=lambda i:abs(cmd[i]))
                    def moving_metrics(row):
                        if row['fell']:
                            return "摔倒"
                        return f"实速 {row['final_velocity'][axis]:.3f}，RMSE {row['tracking_rmse'][axis]:.3f}"
                    body += f"\n命令 {cmd}，76600 为 {moving_metrics(parent_trial)}，本轮 {moving_metrics(trial)}。\n"
            output = report / f"gait_{step}.md"
            temp = output.with_suffix(".tmp")
            temp.write_text(body)
            temp.replace(output)
            subprocess.run(["notify-send", "--app-name=W1196 云端训练", title,
                            summary + "\n" + str(output)], check=True)
            mark.touch()
        previous_step, previous = step, trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    main(parser.parse_args().report)
