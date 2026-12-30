"""Paired CPU MuJoCo regression for V14 forward walking after idle or a turn."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/w1196_v8'))
from evaluate_quiet_walk import COMMANDS, complete_swings
from evaluate_stand_pose import Replay, export
from command_delay import JointCommandDelay

CONDITIONS = ('nominal', 'delay', 'bias', 'combined')
# Same actual seeds and phase offsets are used for all policies, conditions and commands.
SEEDS_AND_PHASES = ((431, 1.80), (617, 2.04), (829, 2.28))
SCENARIOS = {
    f'{start}_to_fwd{tag}': (turn, COMMANDS[key])
    for start, turn in [('stand', 0.), ('left_turn', .7), ('right_turn', -.7)]
    for tag, key in [('03', 'forward_03'), ('05', 'forward_05')]
}
SCENARIOS.update({name: (0., COMMANDS[key]) for name, key in
                  [('backward', 'reverse'), ('left', 'left'), ('right', 'right'),
                   ('turn_left', 'yaw_left'), ('turn_right', 'yaw_right')]})
SCENARIOS['march'] = (0., (0., 0., 0.))

SCALAR_METRICS = (
    'forward_speed_mps', 'lateral_m', 'abs_lateral_m', 'abs_lateral_cm_per_m',
    'terminal_yaw_deg', 'abs_terminal_yaw_deg', 'tilt_rms_deg', 'peak_tilt_deg',
    'mean_body_vx_mps', 'mean_body_vy_mps', 'mean_yaw_rate_rad_s',
    'signed_cmd_axis_speed', 'cmd_axis_error',
)
PAIR_METRICS = ('knee_rom_lr_deg', 'clearance_lr_cm')


class PhysicalTargetDelay(JointCommandDelay):
    """The controller sends encoder-coordinate targets; the plant moves in physical angles."""

    def __init__(self, steps, encoder_bias):
        super().__init__(steps)
        self.bias = encoder_bias

    def compute(self, encoder_target):
        return super().compute(encoder_target - self.bias)

    def reset(self, encoder_target):
        super().reset(encoder_target - self.bias)


class StressReplay(Replay):
    def __init__(self, package):
        super().__init__(package)
        self.nominal_steps = self.command_delay.delays.copy()
        self.knees = [self.dep['joint_names'].index(f'joint_{leg}4') for leg in 'LR']
        self.soles = np.array([[self.model.geom(f'{leg}_sole_{i}').id for i in range(1, 7)]
                               for leg in ('left', 'right')])
        self.sizes = self.model.geom_size[self.soles]
        self.encoder_bias = np.zeros(12, dtype=np.float32)

    def set_condition(self, condition, seed, other_bias_deg):
        # Independent reproducible streams keep geometry, delay and bias paired across the matrix.
        delays = np.random.default_rng([seed, 31]).integers(0, 5, size=12)
        if condition not in ('delay', 'combined'):
            delays.fill(0)
        limits = np.array([.05 if name.endswith('5') else math.radians(other_bias_deg)
                           for name in self.dep['joint_names']])
        bias = np.random.default_rng([seed, 37]).uniform(-limits, limits)
        if condition.startswith('unilateral_'):
            _, joint, sign = condition.split('_')
            # Keep the historical ankle-pitch bias draw fixed; add one held-out knee offset.
            bias = np.where([n.endswith('5') for n in self.dep['joint_names']], bias, 0.)
            index = self.dep['joint_names'].index('joint_' + joint)
            bias[index] = math.radians(other_bias_deg) * {'plus': 1., 'minus': -1.}[sign]
        elif condition not in ('bias', 'combined'):
            bias.fill(0.)
        self.encoder_bias = bias.astype(np.float32)
        self.command_delay = PhysicalTargetDelay(self.nominal_steps + delays, self.encoder_bias)
        return dict(extra_delay_steps=delays.tolist(), encoder_bias_rad=bias.tolist())

    def observe(self):
        if not self.encoder_bias.any():
            return super().observe()
        # Same proprioception and history path as Replay.observe, with the encoder zero error at source.
        body_velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.base, body_velocity, 1)
        self.policy.obs_raw[:3] = body_velocity[:3]
        self.policy.obs_raw[3:7] = self.data.xquat[self.base]
        self.policy.obs_raw[7:19] = self.data.qpos[self.qpos] + self.encoder_bias
        self.policy.obs_raw[19:31] = self.data.qvel[self.dofs]
        return self.policy.observation()

    def heading(self):
        xaxis = self.data.xmat[self.base].reshape(3, 3)[:, 0]
        return math.atan2(xaxis[1], xaxis[0])

    def sole_heights(self):
        return (self.data.geom_xpos[self.soles, 2] - self.sizes[..., 0]
                - abs(self.data.geom_xmat[self.soles, 8]) * self.sizes[..., 1]).min(axis=1)


def trial(sim, condition, scenario, seed, prelude, other_bias_deg):
    perturbation = sim.set_condition(condition, seed, other_bias_deg)
    yaw_before, command = SCENARIOS[scenario]
    forward = command[0] > 0.
    duration = 22. if forward else 8.
    precommand = [.3, 0., 0.] if scenario == 'march' else [0., 0., yaw_before]
    preswitch_s = 2. if yaw_before or scenario == 'march' else 0.
    dt = sim.policy.step_dt
    sim.reset()
    sim.command.fill(0.)
    # Settle for 1 s on the declared default PD, then start the global policy clock.
    for _ in range(round(1. / sim.model.opt.timestep)):
        sim.apply_target()
        mujoco.mj_step(sim.model, sim.data)
    sim.data.qpos[sim.qpos] += np.random.default_rng(seed).uniform(-.006, .006, 12)
    mujoco.mj_forward(sim.model, sim.data)
    t_turn = round(prelude / dt)
    t_switch = t_turn + round(preswitch_s / dt)
    steps = round(duration / dt)
    heads, heights = [], []
    row = dict(condition=condition, scenario=scenario, seed=seed, prelude_s=prelude,
               preturn_command_rad_s=yaw_before, precursor_cmd=precommand, command=list(command),
               switch_policy_tick=t_switch, planned_cmd_ticks=steps, **perturbation)
    for i in range(t_switch + steps):
        if i == t_turn:
            sim.command[:] = precommand
        if i == t_switch:
            sim.command[:] = command
            origin = sim.data.xpos[sim.base, :2].copy()
            yaw0 = sim.heading()
        sim.step()
        if i >= t_switch:
            heads.append(sim.heading())
            heights.append(sim.sole_heights())
        if sim.fallen:
            return dict(row, fell=True, executed_policy_ticks=i+1, time_from_command_s=(i + 1 - t_switch) * dt)
    # Heading and displacement are tied to the actual robot at the command transition.
    # This retains both the turn-to-straight transient and losses from veering at cruise.
    delta = sim.data.xpos[sim.base, :2] - origin
    x = float(delta @ [math.cos(yaw0), math.sin(yaw0)])
    y = float(delta @ [-math.sin(yaw0), math.cos(yaw0)])
    yaw = np.unwrap([yaw0, *heads]) - yaw0
    yaw_deg = float(np.degrees(yaw[-1]))
    skip = round(2. / dt)
    steady = np.asarray(sim.rows)[t_switch + skip:]
    height_cm = np.asarray(heights)[skip:] * 100.
    clearance = []
    swing_counts = []
    for leg, force in enumerate((-3, -4)):  # Replay stores wrench columns in R, L order.
        peaks = complete_swings(steady[:, force], height_cm[:, leg])
        swing_counts.append(len(peaks))
        clearance.append(float(np.median(peaks)) if peaks else 0.)
    knee = np.rad2deg(np.ptp(np.quantile(steady[:, [23+j for j in sim.knees]],
                                          [.05, .95], axis=0), axis=0))
    vx, vy = steady[:, 4:6].mean(axis=0)
    wz = float((yaw[-1] - yaw[skip]) / ((steps - skip) * dt))
    axis = int(np.argmax(np.abs(command)))
    achieved = float((vx, vy, wz)[axis])
    return dict(row, fell=False, executed_policy_ticks=t_switch+steps, time_from_command_s=duration, forward_speed_mps=x / duration,
                lateral_m=y, abs_lateral_m=abs(y),
                abs_lateral_cm_per_m=100. * abs(y) / x if forward and x > .01 else None,
                terminal_yaw_deg=yaw_deg, abs_terminal_yaw_deg=abs(yaw_deg),
                tilt_rms_deg=float(np.degrees(np.sqrt(np.mean(steady[:, 10]**2)))),
                peak_tilt_deg=float(np.degrees(np.max(np.asarray(sim.rows)[t_switch:, 10]))),
                mean_body_vx_mps=float(vx), mean_body_vy_mps=float(vy), mean_yaw_rate_rad_s=wz,
                signed_cmd_axis_speed=achieved, cmd_axis_error=abs(command[axis] - achieved),
                knee_rom_lr_deg=knee.tolist(), clearance_lr_cm=clearance, swing_counts_lr=swing_counts)


def summarize(rows):
    live = [r for r in rows if not r['fell']]
    summary = dict(n=len(rows), survived=len(live), fallen=len(rows)-len(live))
    for k in SCALAR_METRICS + PAIR_METRICS:
        values = [r[k] for r in live if r[k] is not None]
        summary[k] = np.mean(values, axis=0).tolist() if values else None
    return summary


def evaluate(package, other_bias_deg):
    manifest = json.loads((package/'manifest.json').read_text())
    sim = StressReplay(package)
    if not sim.dc_motor or len(sim.nominal_steps) != 12:
        raise ValueError('Expected the W1196 twelve-joint DC plant')
    result = dict(schema_version=1, iteration=manifest['iteration'],
                  checkpoint_sha256=manifest['checkpoint_sha256'],
                  plant_sha256=sim.dep['pace_parameters_sha256'],
                  protocol=dict(seeds_and_phases=SEEDS_AND_PHASES, joint_order=sim.dep['joint_names'],
                                conditions=CONDITIONS, surface='flat', physics_dt=sim.model.opt.timestep,
                                zero_settle_pd_s=1, preturn_s=2, preturn_abs_rad_s=.7,
                                forward_s=22, other_commands_s=8, march_precursor_cmd=[.3, 0., 0.], steady_skip_s=2,
                                independent_extra_delay_step_range=[0, 4], extra_ankle5_bias_rad=.05,
                                other_joint_bias_deg=other_bias_deg, zero_bias_application='q_enc=q_phys+b; target_phys=target_enc-b',
                                scope='Synthetic paired transfer trials, not a measured robot-2 plant. Signed lateral is left. '
                                      'Net forward speed and endpoint metrics use the initial horizontal heading. '
                                      'Body-frame velocities, tilt RMS, knee p95-p05 ROM and median complete-swing lowest '
                                      'sole clearance use the steady interval. Missing swings contribute zero clearance. '
                                      'Metrics aggregate survivors; always check fall counts.'),
                  summary={}, trials=[])
    for condition in CONDITIONS:
        result['summary'][condition] = {}
        for scenario in SCENARIOS:
            seeds = SEEDS_AND_PHASES if '_to_fwd' in scenario else SEEDS_AND_PHASES[:2]
            rows = [trial(sim, condition, scenario, seed, phase, other_bias_deg)
                    for seed, phase in seeds]
            result['trials'].extend(rows)
            result['summary'][condition][scenario] = summarize(rows)
        print(f"Finished {condition}", flush=True)
    result['unilateral_holdout'] = {}
    for side in ('L4', 'R4'):
        for sign in ('plus', 'minus'):
            case = f'unilateral_{side}_{sign}'
            result['unilateral_holdout'][case] = {}
            for scenario in ('stand_to_fwd03', 'stand_to_fwd05'):
                rows = [trial(sim, case, scenario, seed, phase, other_bias_deg)
                        for seed, phase in SEEDS_AND_PHASES[:2]]
                result['trials'].extend(rows)
                result['unilateral_holdout'][case][scenario] = summarize(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--package', type=Path)
    src.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='JSON file path')
    parser.add_argument('--other-bias-deg', type=float, choices=(.5, 1.), default=1.)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='v14-continuation-') as tmp:
        package = args.package
        if args.checkpoint:
            package = Path(tmp) / 'policy'
            export(args.checkpoint, package)
        result = evaluate(package, args.other_bias_deg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=args.output.parent, suffix='.tmp', delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    Path(f.name).replace(args.output)


if __name__ == '__main__':
    main()
