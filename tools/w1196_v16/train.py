"""Train or resume a W1196 V16 velocity policy on local flat terrain."""
import argparse
import copy
from datetime import datetime
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-W1196-LowSpeed-V16-PACE-DC"
FIT_FILES = ("pace_parameters.json", "pace_replay_validation.json", "pace_selection.json")
V14_ENV = ROOT / "deploy/policies/w1196_v14_marching_42000/params/env.yaml"
LEGGEDLAB_RECIPE = "leggedlab_g1_flat_scaled"
REDUCED_TRANSLATION = "backward_lateral_020"
REDUCED_RANGES = {"lin_vel_x": (-.20, .30), "lin_vel_y": (-.20, .20)}
LEGGEDLAB_COMMIT = "708d90ba398697f759d4e4b38d237fdd266df782"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "deploy/rl_real_py"))
from w1196_v8.validation import verify_inputs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New run directory")
    parser.add_argument("--fit", type=Path, default=ROOT / "reports/w1196_v14_paired_fit_20261126")
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, help="Resume policy, critic and Adam from a V16 checkpoint")
    parser.add_argument("--prelift-evaluations", type=Path, help="Advance the 14 to 9 cm curriculum using same-run MuJoCo onset evaluations")
    parser.add_argument("--landing-load-transfer", action="store_true",
                        help="Credit a receiving foot across support exchange and grade its swing height up to 3 cm")
    parser.add_argument("--swing-velocity-scale", type=float, help="Fraction of the hip-pitch and knee speed cost on a fully unloaded forward-swing leg")
    parser.add_argument("--strong-start-drift", action="store_true",
                        help="Penalize forward COM travel over 2 cm before the first supported swing")
    parser.add_argument("--directional-exchange", action="store_true", help="Train timed directional landings and sample low-speed standing starts")
    parser.add_argument("--early-forward-landing", action="store_true", help="Reward an early forward swing after the same foot takes load")
    parser.add_argument("--prelift-pitch-deg", type=float, help="Tighten forward pitch only before the first verified swing")
    parser.add_argument("--forward-landing-time", action="store_true", help="Score forward single support on confirmed load transfer")
    parser.add_argument("--active-forward-stride", action="store_true", help="Grade timely receiving-foot contact and sustained pelvis-relative forward strides")
    parser.add_argument("--quiet-action-smoothing", action="store_true",
                        help="Add action-rate cost in settled zero-command stance (default extra weight -0.06)")
    parser.add_argument("--quiet-action-rate-weight", type=float,
                        help="Override the extra settled-stance action-rate weight; must be negative")
    parser.add_argument("--relax-swing-pitch-knee", action="store_true", help="Reduce forward swing hip-pitch and knee deviation to -0.005")
    parser.add_argument("--six-cm-lift", action="store_true", help="Score first forward lift at a 6 cm COM threshold and reinforce supported swing clearance")
    parser.add_argument("--forward-lateral-window", action="store_true", help="Average lateral speed only during sustained pure forward commands")
    parser.add_argument("--forward-swing-progress", action="store_true", help="Shape load transfer and directional swing at forward starts")
    parser.add_argument("--timely-lift", action="store_true", help="Discount late first-swing preparation and extend the forward pitch cost")
    parser.add_argument("--active-start", action="store_true", help="Shape supported lift and excessive forward onset pitch")
    parser.add_argument("--two-step-start", action="store_true", help="Train the first two steps after a settled stand")
    yaw_penalty = parser.add_mutually_exclusive_group()
    yaw_penalty.add_argument("--no-base-yaw", dest="base_yaw_weight", action="store_const", const=0.,
                             help="Set the extra low-turn-command yaw penalty weight to zero")
    yaw_penalty.add_argument("--base-yaw-weight", type=float,
                             help="Low-turn-command yaw penalty weight; defaults to the parent or task value")
    parser.add_argument("--action-rate-weight", type=float, choices=(-.01, -.02, -.04),
                        help="LeggedLab action difference penalty; defaults to the parent or task weight")
    parser.add_argument("--global-joint-velocity", action="store_true",
                        help="Apply the V14 all-joint measured velocity penalty at every step")
    quiet_motion = parser.add_mutually_exclusive_group()
    quiet_motion.add_argument("--quiet-joint-vel", action="store_true",
                              help="Penalize measured joint speed squared during undisturbed zero commands")
    quiet_motion.add_argument("--quiet-target-change", action="store_true",
                        help="Penalize large joint target changes during undisturbed zero commands")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--dense-single-support", action="store_true",
                        help="Reward single support each frame outside perturbation recovery")
    timing.add_argument("--v14-step-timing", action="store_true", help="Match the V14 contact and swing durations during translation")
    parser.add_argument("--measured-gait", action="store_true",
                        help="Use measured quiet posture, normalized movement gate and loaded sole slip")
    parser.add_argument("--quiet-default-target", action="store_true",
                        help="Reward the default joint target during undisturbed zero commands")
    parser.add_argument("--reduced-translation", action="store_true",
                        help="Use 0.20 m/s backward/lateral limits with proportional tracking widths")
    parser.add_argument("--xy-tracking-weight", type=float, choices=(1., 2.),
                        help="Planar speed reward weight; defaults to the parent or task configuration")
    parser.add_argument("--backward-lateral-std", type=float, choices=(.15, .50),
                        help="Set backward and lateral tracking widths together (m/s); otherwise inherit them")
    parser.add_argument("--yaw-tracking-weight", type=float, choices=(1., 2.),
                        help="Yaw-rate tracking reward weight for both turn directions; otherwise inherit it")
    parser.add_argument("--failure-cost", type=float, choices=(2., 4., 5.),
                        help="Points deducted once per early termination; defaults to the parent or task configuration")
    parser.add_argument("--last-iteration", type=int, default=200000,
                        help="Inclusive final checkpoint label (RSL starts at iteration zero)")
    parser.add_argument("--check-only", action="store_true",
                        help="Initialize Isaac and run the same preflight without PPO updates")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.base_yaw_weight is not None and not (math.isfinite(args.base_yaw_weight) and args.base_yaw_weight <= 0):
        parser.error("--base-yaw-weight must be finite and nonpositive")
    if args.num_envs < 1 or args.last_iteration < 0:
        parser.error("Expected positive num_envs and nonnegative last-iteration")
    if args.output is None:
        label = "check" if args.check_only else ("resume" if args.checkpoint else "scratch")
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        args.output = ROOT / "logs/rsl_rl/w1196_v16_lowspeed" / f"{stamp}_{label}_{args.num_envs}_seed{args.seed}"
    args.output = args.output.resolve()
    args.fit = args.fit.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
        model, _, label = args.checkpoint.stem.partition("_")
        if (not args.checkpoint.is_file() or model != "model" or not label.isdecimal()
                or args.checkpoint.suffix != ".pt" or int(label) >= args.last_iteration):
            parser.error("--checkpoint must be an existing model_N.pt before the target iteration")
    return args


def main(args, admission):
    import gymnasium as gym
    import torch
    import yaml
    from isaaclab.managers import RewardTermCfg
    from isaaclab.utils.io import dump_yaml
    from types import SimpleNamespace
    from pace_sim2real.utils import PaceDCMotor
    from rsl_rl.runners import OnPolicyRunner
    from rl_real_py.pace_config import load_pace_parameters
    import unitree_rl_lab.tasks
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.export import export_deploy_cfg
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.runtime import CheckedRslRlVecEnvWrapper
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v6.body_env_cfg import delay_randomization_contract, zero_bias_contract
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v8.body_env_cfg import W1196V8EnvCfg, apply_pace
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.exploration import bound_exploration
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.commands import LowSpeedVelocityCommand
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.configuration import W1196V16EnvCfg, W1196V16RunnerCfg
    from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.standing import (
        ForwardWindowTracking, early_termination, quiet_default_target, tracking_xy, tracking_xy_yaw_frame, tracking_yaw, tracking_yaw_world,
    )
    from w1196_v2.finetune_state import restore

    start_curriculum = None

    class CheckpointRunner(OnPolicyRunner):
        """Publish the entire checkpoint together for the concurrent local evaluator."""
        def save(self, path, infos=None):
            dest = Path(path)
            if start_curriculum is not None:
                iteration = int(dest.stem.removeprefix("model_"))
                start_curriculum.update(iteration)
                env._v16_prelift_zero_m = start_curriculum.limit_cm / 100.
                infos = dict(infos or {}, v16_prelift_zero_cm=start_curriculum.limit_cm)
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".saving_", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                super().save(str(temporary), infos=infos)
                os.replace(temporary, dest)
            finally:
                temporary.unlink(missing_ok=True)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = W1196V16EnvCfg()
    agent = W1196V16RunnerCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = args.device
    agent.max_iterations = args.last_iteration + 1
    assert agent.save_interval == 100 and not agent.resume
    assert agent.logger == "tensorboard" and not agent.policy.actor_obs_normalization
    assert cfg.pace_randomization_profile == "per_joint"
    assert tuple(cfg.pace_extra_delay_steps) == (0, 4)
    zero_cfg = cfg.events.joint_zero_bias.params
    assert zero_cfg["other_joint_bias_deg"] == .5 and tuple(zero_cfg["bias_range"]) == (-.05, .05)
    bias_contract = zero_bias_contract(zero_cfg["other_joint_bias_deg"])
    fit_path = args.fit / FIT_FILES[0]
    first_iteration = 0
    parent_env = None
    continuation = None
    inherited_reduction = False
    reward_variant = LEGGEDLAB_RECIPE
    control_dt = cfg.sim.dt * cfg.decimation
    if args.checkpoint:
        parent_run = args.checkpoint.parent
        parent = json.loads((parent_run / "provenance.json").read_text())
        if parent["task"] != TASK or parent["pace_sha256"] != admission["parameters_sha256"]:
            raise ValueError("Checkpoint task or PACE dynamics differ from the selected V16 run")
        reward_variant = parent["reward_variant"]
        if parent.get("command_profile") not in (None, REDUCED_TRANSLATION):
            raise ValueError("Unknown V16 parent command profile")
        inherited_reduction = parent.get("command_profile") == REDUCED_TRANSLATION
        if reward_variant == "early_termination":
            # A historical resume must also restore the old feet, joint and action terms.
            failure_term = cfg.rewards.early_termination
            cfg.rewards = W1196V8EnvCfg().rewards
            cfg.rewards.gait = cfg.rewards.feet_clearance = cfg.rewards.alive = None
            cfg.rewards.early_termination = failure_term
            cfg.rewards.track_lin_vel_xy.func = tracking_xy
            cfg.rewards.track_ang_vel_z.func = tracking_yaw
            cmd = cfg.commands.base_velocity
            cmd.class_type = LowSpeedVelocityCommand
            cmd.rel_standing_envs = .30
            cmd.resampling_time_range = (3., 3.)
            cmd.heading_command = False
            cmd.rel_heading_envs = 0.
            cmd.heading_control_stiffness = 1.
            cmd.ranges.heading = cmd.limit_ranges.heading = None
        elif reward_variant != LEGGEDLAB_RECIPE:
            raise ValueError(f"Unknown V16 checkpoint reward configuration: {reward_variant}")
        parent_env = yaml.load((parent_run / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    quiet_target = args.quiet_default_target or (parent_env is not None and "quiet_default_target" in parent_env["rewards"])
    measured_gait = args.measured_gait or (parent_env is not None and
        isinstance(parent_env["rewards"].get("quiet_measured_pose"), dict))
    dense_single_support = args.dense_single_support
    aligned_timing = args.v14_step_timing
    if parent_env is not None and reward_variant == LEGGEDLAB_RECIPE:
        timing_params = parent_env["rewards"]["feet_air_time"]["params"]
        if not (args.v14_step_timing or args.dense_single_support):
            aligned_timing = "stance_s" in timing_params
            dense_single_support = timing_params.get("recovered_only") == "true"
    quiet_target_change = args.quiet_target_change or (parent_env is not None and
        isinstance(parent_env["rewards"].get("quiet_target_change"), dict))
    quiet_joint_vel = args.quiet_joint_vel or (parent_env is not None and
        isinstance(parent_env["rewards"].get("quiet_joint_vel"), dict))
    if quiet_target_change and quiet_joint_vel:
        raise ValueError("Start separate velocity and target-change trials from a common checkpoint")
    if quiet_joint_vel and not measured_gait:
        raise ValueError("Quiet joint velocity requires the measured gait profile")
    if quiet_target_change and not measured_gait:
        raise ValueError("Quiet target change requires the measured gait profile")
    if (aligned_timing or dense_single_support) and not measured_gait:
        raise ValueError("The selected step timing requires the measured gait profile")
    if measured_gait:
        if reward_variant != LEGGEDLAB_RECIPE or args.quiet_default_target:
            raise ValueError("Measured gait requires the LeggedLab recipe and replaces quiet-default-target")
        from w1196_v16.gait_profile import configure as configure_measured_gait
        configure_measured_gait(cfg, aligned_timing, quiet_target_change, quiet_joint_vel, dense_single_support)
        quiet_target = False
    timely_lift = args.timely_lift or (parent_env is not None and "prelift_full_m" in
        parent_env["rewards"].get("first_two_steps", {}).get("params", {}))
    six_cm_lift = args.six_cm_lift or (parent_env is not None and "supported_swing_clearance" in parent_env["rewards"])
    if six_cm_lift and not timely_lift:
        raise ValueError("Signed pre-lift COM scoring requires timely-lift shaping")
    relax_swing = args.relax_swing_pitch_knee or (parent_env is not None and
        "swing_scale" in parent_env["rewards"]["joint_deviation_legs"]["params"])
    if relax_swing:
        from isaaclab.managers import SceneEntityCfg
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import forward_swing_joint_deviation
        joints = [f"joint_{side}{joint}" for side in ("R", "L") for joint in (1, 4, 5, 6)]
        feet = ["Link_R6", "Link_L6"]
        term = cfg.rewards.joint_deviation_legs
        assert term.weight == -.02
        term.func = forward_swing_joint_deviation
        term.params = dict(asset_cfg=SceneEntityCfg("robot", joint_names=joints, preserve_order=True),
                           sensor_cfg=SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
                           swing_scale=.25)
    if args.forward_swing_progress and not timely_lift:
        raise ValueError("Forward swing progress requires timely-lift shaping")
    active_start = timely_lift or args.active_start or (parent_env is not None and "forward_start_lean" in parent_env["rewards"])
    two_step = active_start or args.two_step_start or (parent_env is not None and "first_two_steps" in parent_env["rewards"])
    if two_step:
        if not measured_gait:
            raise ValueError("Two-step starts require the measured gait setup")
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.two_step import ActiveStartCommand, FirstTwoSteps, TwoStepCommand, forward_start_lean
        from isaaclab.managers import SceneEntityCfg
        cfg.commands.base_velocity.class_type = ActiveStartCommand if active_start else TwoStepCommand
        slip = cfg.rewards.loaded_sole_slip.params
        feet = ["Link_R6", "Link_L6"]
        cfg.rewards.first_two_steps = RewardTermCfg(func=FirstTwoSteps, weight=1., params=dict(
            asset_cfg=SceneEntityCfg("robot", body_names=feet, preserve_order=True),
            sensor_cfg=SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
            endpoints=slip["endpoints"], radii=slip["radii"]))
        if active_start:
            cfg.rewards.first_two_steps.params.update(lift_bonus=.18, target_lift_m=.015)
            cfg.rewards.forward_start_lean = RewardTermCfg(func=forward_start_lean, weight=-.20,
                params=dict(threshold_deg=7., scale_deg=8., duration_s=1.))
            if timely_lift:
                previous = (parent_env or {}).get("rewards", {}).get("first_two_steps", {}).get("params", {})
                full_m = .03 if args.timely_lift else float(previous.get("prelift_full_m", .03))
                cfg.rewards.first_two_steps.params.update(prelift_full_m=full_m, prelift_zero_m=.14)
                if args.forward_swing_progress or "forward_swing_m" in previous:
                    cfg.rewards.first_two_steps.params["forward_swing_m"] = float(previous.get("forward_swing_m", .015))
                cfg.rewards.forward_start_lean.params["linear_tail"] = True
                if six_cm_lift:
                    from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import SupportedSwingClearance
                    cfg.rewards.first_two_steps.params.update(com_boundary_m=.06, com_scale=.30)
                    cfg.rewards.supported_swing_clearance = RewardTermCfg(func=SupportedSwingClearance, weight=.60,
                        params=dict(asset_cfg=SceneEntityCfg("robot", body_names=feet, preserve_order=True),
                                    sensor_cfg=SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
                                    endpoints=slip["endpoints"], radii=slip["radii"], target_m=.03))
    landing_transfer = args.landing_load_transfer or (parent_env is not None and
        "handoff_lift_m" in parent_env["rewards"].get("first_two_steps", {}).get("params", {}))
    if landing_transfer:
        if not six_cm_lift or "forward_swing_m" not in cfg.rewards.first_two_steps.params:
            raise ValueError("Landing transfer requires the forward swing and six-cm start recipe")
        cfg.rewards.first_two_steps.params["handoff_lift_m"] = .03
    active_stride = args.active_forward_stride or "forward_stride_landing" in (parent_env or {}).get("rewards", {})
    if active_stride:
        if not landing_transfer:
            raise ValueError("Active forward stride requires the landing load-transfer recipe")
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import ForwardStrideLanding
        cfg.rewards.first_two_steps.params["swing_target_s"] = .25
        cfg.rewards.forward_stride_landing = RewardTermCfg(func=ForwardStrideLanding, weight=.4, params=dict(
            asset_cfg=SceneEntityCfg("robot", body_names=feet, preserve_order=True),
            sensor_cfg=SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
            endpoints=slip["endpoints"], radii=slip["radii"], swing_target_s=.25, max_swing_s=.4))
    forward_landing_time = args.forward_landing_time or "forward_landing_time" in (parent_env or {}).get("rewards", {})
    if forward_landing_time:
        if not (active_stride and dense_single_support):
            raise ValueError("Forward landing timing requires both forward stride and dense single support")
        cfg.rewards.feet_air_time.params["exclude_forward"] = True
        params = copy.deepcopy(cfg.rewards.forward_stride_landing.params)
        params.update(timing_min_s=.10, timing_target_s=.26, timing_plateau_s=.30)
        cfg.rewards.forward_landing_time = RewardTermCfg(func=ForwardStrideLanding, weight=.40, params=params)
    strong_start = args.strong_start_drift or "start_drift_free_m" in (
        (parent_env or {}).get("rewards", {}).get("first_two_steps", {}).get("params", {}))
    if strong_start:
        if not active_stride:
            raise ValueError("Strong start drift requires the forward-stride recipe")
        cfg.rewards.first_two_steps.params["start_drift_free_m"] = .02
    parent_lean = (parent_env or {}).get("rewards", {}).get("forward_start_lean", {}).get("params", {})
    prelift_pitch_deg = args.prelift_pitch_deg
    if prelift_pitch_deg is None and "post_lift_threshold_deg" in parent_lean:
        prelift_pitch_deg = float(parent_lean["threshold_deg"])
    if prelift_pitch_deg is not None:
        if not strong_start or not 0 < prelift_pitch_deg < 7:
            raise ValueError("Prelift pitch requires the strong-start recipe and a threshold between 0 and 7 degrees")
        lean = cfg.rewards.forward_start_lean
        lean.params.update(post_lift_threshold_deg=lean.params["threshold_deg"],
                           post_lift_scale_deg=lean.params["scale_deg"], post_lift_weight_ratio=lean.weight / -.8,
                           threshold_deg=prelift_pitch_deg, scale_deg=4.)
        lean.weight = -.8
    early_forward_landing = args.early_forward_landing or "early_landing_bonus" in (
        (parent_env or {}).get("rewards", {}).get("first_two_steps", {}).get("params", {}))
    if early_forward_landing:
        if not strong_start:
            raise ValueError("Early forward landing requires the strong-start recipe")
        cfg.rewards.first_two_steps.params.update(early_landing_bonus=1., early_full_m=.04, early_zero_m=.07)
    directional_exchange = args.directional_exchange or "directional_landing" in (parent_env or {}).get("rewards", {})
    if directional_exchange:
        if not (early_forward_landing and forward_landing_time):
            raise ValueError("Directional exchange requires the calibrated forward landing recipe")
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.two_step import DirectionalStartCommand
        cfg.commands.base_velocity.class_type = DirectionalStartCommand
        cfg.rewards.feet_air_time.params["exclude_exchange"] = True
        cfg.rewards.supported_swing_clearance.params["exchange_air_limit_s"] = .45
        params = copy.deepcopy(cfg.rewards.forward_landing_time.params)
        params.update(axis_exchange=True, timing_min_s=.04, timing_target_s=.20,
                      timing_plateau_s=.38, max_swing_s=.55)
        cfg.rewards.directional_landing = RewardTermCfg(func=ForwardStrideLanding, weight=1.2, params=params)
    parent_quiet_rate = (parent_env or {}).get("rewards", {}).get("quiet_action_rate") or {}
    quiet_smoothing = bool(args.quiet_action_smoothing or args.quiet_action_rate_weight is not None or parent_quiet_rate)
    if quiet_smoothing:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import quiet_action_rate
        quiet_rate_weight = float(parent_quiet_rate.get("weight", -.06))
        if args.quiet_action_rate_weight is not None:
            quiet_rate_weight = args.quiet_action_rate_weight
        if not math.isfinite(quiet_rate_weight) or quiet_rate_weight >= 0:
            raise ValueError("Quiet action-rate weight must be finite and negative")
        cfg.rewards.quiet_action_rate = RewardTermCfg(func=quiet_action_rate, weight=quiet_rate_weight,
            params=dict(stop_buffer_s=.4, ramp_s=.3))
    if quiet_target:
        if reward_variant != LEGGEDLAB_RECIPE:
            raise ValueError("Quiet target reward requires V16 LeggedLab commands")
        cfg.rewards.quiet_default_target = RewardTermCfg(func=quiet_default_target, weight=1.,
            params=dict(width_deg=8., stop_buffer_s=.4, ramp_s=.3))
    if args.base_yaw_weight is not None:
        cfg.rewards.base_yaw.weight = args.base_yaw_weight
    elif parent_env is not None:
        cfg.rewards.base_yaw.weight = float(parent_env["rewards"]["base_yaw"]["weight"])
    if args.action_rate_weight is not None and reward_variant != LEGGEDLAB_RECIPE:
        raise ValueError("Action rate overrides require the LeggedLab reward configuration")
    if args.global_joint_velocity and reward_variant != LEGGEDLAB_RECIPE:
        raise ValueError("Global joint velocity override requires the LeggedLab reward configuration")
    global_joint_velocity = reward_variant == LEGGEDLAB_RECIPE and (
        args.global_joint_velocity or isinstance((parent_env or {}).get("rewards", {}).get("joint_vel"), dict))
    if global_joint_velocity:
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.mdp.rewards import joint_vel_l2
        cfg.rewards.joint_vel = RewardTermCfg(func=joint_vel_l2, weight=-.001)
    parent_vel = (parent_env or {}).get("rewards", {}).get("joint_vel")
    parent_vel_params = parent_vel["params"] if isinstance(parent_vel, dict) else {}
    swing_velocity_scale = args.swing_velocity_scale
    if swing_velocity_scale is None and "swing_scale" in parent_vel_params:
        swing_velocity_scale = float(parent_vel_params["swing_scale"])
    if swing_velocity_scale is not None:
        if not global_joint_velocity or not 0. < swing_velocity_scale <= 1.:
            raise ValueError("Forward swing velocity scaling needs a global speed cost and a scale in (0, 1]")
        from isaaclab.managers import SceneEntityCfg
        from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import forward_swing_joint_velocity
        swing_joints = [f"joint_{side}{joint}" for side in ("R", "L") for joint in (1, 4)]
        cfg.rewards.joint_vel.func = forward_swing_joint_velocity
        cfg.rewards.joint_vel.params = dict(
            asset_cfg=SceneEntityCfg("robot", joint_names=swing_joints, preserve_order=True),
            sensor_cfg=SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            swing_scale=swing_velocity_scale)
    expected_action_rate = -.01
    if reward_variant == LEGGEDLAB_RECIPE:
        if parent_env is not None:
            expected_action_rate = float(parent_env["rewards"]["action_rate"]["weight"])
        if args.action_rate_weight is not None:
            expected_action_rate = args.action_rate_weight
        cfg.rewards.action_rate.weight = expected_action_rate
    xy = cfg.rewards.track_lin_vel_xy
    yaw = cfg.rewards.track_ang_vel_z
    failure_cfg = cfg.rewards.early_termination
    if parent_env is not None:
        parent_xy = parent_env["rewards"]["track_lin_vel_xy"]
        parent_yaw = parent_env["rewards"]["track_ang_vel_z"]
        failure_cfg.weight = float(parent_env["rewards"]["early_termination"]["weight"])
        xy.weight = float(parent_xy["weight"])
        yaw.weight = float(parent_yaw["weight"])
        xy.params = {key: float(value) for key, value in parent_xy["params"].items()}
        yaw.params = {key: float(value) for key, value in parent_yaw["params"].items()}
        first_iteration = int(args.checkpoint.stem.removeprefix("model_")) + 1
    forward_window = args.forward_lateral_window or (
        parent_env is not None and parent_xy["func"].endswith(":ForwardWindowTracking"))
    if forward_window:
        if reward_variant != LEGGEDLAB_RECIPE:
            raise ValueError("Forward window requires heading-frame velocity tracking")
        xy.func = ForwardWindowTracking
    if args.xy_tracking_weight is not None:
        xy.weight = args.xy_tracking_weight
    if args.yaw_tracking_weight is not None:
        yaw.weight = args.yaw_tracking_weight
    if args.backward_lateral_std is not None:
        xy.params.update(std_backward=args.backward_lateral_std, std_y=args.backward_lateral_std)
    reduced = args.reduced_translation or inherited_reduction
    if reduced:
        if reward_variant != LEGGEDLAB_RECIPE or args.backward_lateral_std is not None:
            raise ValueError("The reduced translation profile uses proportionally scaled LeggedLab widths")
        cmd = cfg.commands.base_velocity
        if not inherited_reduction:
            xy.params["std_backward"] *= REDUCED_RANGES["lin_vel_x"][0] / cmd.ranges.lin_vel_x[0]
            xy.params["std_y"] *= REDUCED_RANGES["lin_vel_y"][1] / cmd.ranges.lin_vel_y[1]
        for field in ("ranges", "limit_ranges"):
            for axis, bounds in REDUCED_RANGES.items():
                setattr(getattr(cmd, field), axis, bounds)
    if args.failure_cost is not None:
        failure_cfg.weight = -args.failure_cost / control_dt
    failure_cost = -failure_cfg.weight * control_dt
    assert failure_cost in (2., 4., 5.)
    assert xy.weight in (1., 2.) and yaw.weight in (1., 2.)
    if reward_variant == LEGGEDLAB_RECIPE:
        expected_widths = dict(std_forward=.15, std_backward=.15, std_y=.15)
        if parent_env is not None:
            expected_widths = {key: float(value) for key, value in parent_xy["params"].items()}
        if args.backward_lateral_std is not None:
            expected_widths.update(std_backward=args.backward_lateral_std, std_y=args.backward_lateral_std)
        if reduced and not inherited_reduction:
            expected_widths["std_backward"] *= 2. / 3.
            expected_widths["std_y"] *= 2. / 3.
        assert all(math.isclose(xy.params[key], value) for key, value in expected_widths.items())
        assert math.isclose(yaw.params["std"], .5 * .5 / 1.57)
        if not args.checkpoint:
            assert xy.weight == (args.xy_tracking_weight or 1.) and yaw.weight == (args.yaw_tracking_weight or 1.)
            assert failure_cost == (args.failure_cost or 4.)
    else:
        assert xy.params["std_backward"] in (.15, .50)
        assert xy.params == dict(std_forward=.30, std_backward=xy.params["std_backward"], std_y=xy.params["std_backward"])
        assert yaw.params == dict(std=.25)
    tracking = dict(xy_weight=xy.weight, yaw_weight=yaw.weight, xy_width_m_s=dict(xy.params),
                    yaw_width_rad_s=yaw.params["std"])
    physics = apply_pace(cfg, fit_path)
    assert digest(Path(inspect.getfile(PaceDCMotor))) == physics["official_actuator_sha256"]
    env = gym.make(TASK, cfg=cfg).unwrapped
    try:
        if args.checkpoint:
            # The wrapper resets the environments and schedules their first pushes against this clock.
            env.common_step_counter = first_iteration * agent.num_steps_per_env
            env._sim_step_counter = env.common_step_counter * cfg.decimation
        if args.prelift_evaluations is not None:
            if not timely_lift:
                raise ValueError("First-step curriculum requires timely-lift rewards")
            from w1196_v16.start_curriculum import StartCurriculum
            checkpoint_infos = (torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("infos") or {}) if args.checkpoint else {}
            initial_cm = checkpoint_infos.get("v16_prelift_zero_cm", 14)
            assert isinstance(initial_cm, int) and 9 <= initial_cm <= 14
            start_curriculum = StartCurriculum(args.output, args.prelift_evaluations, first_iteration - 1, initial_cm, load_transfer=landing_transfer)
            start_curriculum.update(first_iteration - 1)
            env._v16_prelift_zero_m = initial_cm / 100.
        wrapped = CheckedRslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = CheckpointRunner(wrapped, agent.to_dict(), log_dir=str(args.output), device=env.device)
        assert runner.current_learning_iteration == 0 and not runner.alg.optimizer.state
        bound_exploration(runner.alg, agent.exploration_std_bounds)
        torch.testing.assert_close(runner.alg.policy.std, torch.full_like(runner.alg.policy.std, agent.policy.init_noise_std))
        if args.checkpoint:
            continuation = restore(runner, args.checkpoint, first_iteration - 1)
            assert runner.current_learning_iteration == first_iteration
            assert env.common_step_counter == first_iteration * agent.num_steps_per_env
            continuation.update(global_control_tick=env.common_step_counter, physics_tick=env._sim_step_counter,
                                fresh_episodes=True, rng_and_simulator_state_restored=False,
                                previous_xy_weight=float(parent_xy["weight"]), xy_weight=xy.weight,
                                previous_yaw_weight=float(parent_yaw["weight"]),
                                previous_xy_width_m_s={key: float(value) for key, value in parent_xy["params"].items()},
                                previous_yaw_width_rad_s=float(parent_yaw["params"]["std"]), tracking=tracking)
            write_json(args.output / "continuation.json", continuation)
        obs = wrapped.get_observations()["policy"]
        assert obs.shape == (args.num_envs, 705) and torch.isfinite(obs).all()
        assert env.action_manager.total_action_dim == 12
        assert env.observation_manager.active_terms["policy"][-1] == "gait_phase"
        assert not obs[:, -30:].any()
        for group in (cfg.observations.policy, cfg.observations.critic):
            term = group.gait_phase
            assert term.params["constant_zero"] is True and not term.func(env, **term.params).any()
        assert not ({"gait", "feet_clearance", "walk_symmetry"} & set(env.reward_manager.active_terms))

        commands = env.command_manager.get_command("base_velocity")
        zero = commands.eq(0).all(dim=1)
        initial_command_fraction = zero.float().mean().item()
        cmd = cfg.commands.base_velocity
        expected = cmd.rel_standing_envs
        if reward_variant == LEGGEDLAB_RECIPE:
            assert expected == .20 and cmd.resampling_time_range == (10., 10.)
            assert cmd.heading_command and cmd.rel_heading_envs == 1.
            assert tuple(cmd.ranges.heading) == (-math.pi, math.pi)
            assert math.isclose(cmd.heading_control_stiffness, .50 / math.pi)
            # Each environment independently samples a Bernoulli standing flag.
            block_fraction = cmd.class_type.block_fraction if two_step else 0.
            initial_expected = block_fraction + (1. - block_fraction) * expected
            tolerance = 5 * math.sqrt(initial_expected * (1 - initial_expected) / args.num_envs) + 1 / args.num_envs
        else:
            tolerance = 2 / args.num_envs + .002  # Historical staggered integer clock slots.
        assert abs(initial_command_fraction - (initial_expected if reward_variant == LEGGEDLAB_RECIPE else expected)) <= tolerance
        assert commands[:, :2].norm(dim=1).max() <= .30001 and commands[:, 2].abs().max() <= .50001

        if reduced:
            x, y = commands[:, 0], commands[:, 1]
            x_limit = torch.where(x < 0., -cmd.ranges.lin_vel_x[0], cmd.ranges.lin_vel_x[1])
            assert ((x / x_limit).square() + (y / cmd.ranges.lin_vel_y[1]).square()).max() <= 1.00001
            if args.num_envs >= 1024:
                assert x.min() < -.18 and x.max() > .27 and y.min() < -.18 and y.max() > .18

        robot = env.scene["robot"]
        extra = env.pace_extra_delay
        bias = env._joint_zero_bias
        assert extra.shape == bias.shape == (args.num_envs, 12)
        assert extra.min() >= 0 and extra.max() <= 4
        if args.num_envs >= 32:
            assert torch.unique(extra.T, dim=0).shape[0] == 12
        assert len(robot.actuators) == 12
        for name, actuator in robot.actuators.items():
            assert type(actuator) is PaceDCMotor and not actuator.is_implicit_model
            fit = physics["joints"][name]
            actual = env.pace_delay_sampler.for_joint(name) + fit["command_delay_steps"]
            for buf in actuator.delay_buffers.values():
                torch.testing.assert_close(buf.time_lags, actual, check_dtype=False)
            joint_bias = bias[:, robot.joint_names.index("joint_" + name)]
            assert joint_bias.abs().max() <= (.05 if name.endswith("5") else math.radians(.5))
            if args.num_envs >= 32:
                assert joint_bias.min() < 0 < joint_bias.max()

        for file in FIT_FILES:
            shutil.copy2(args.fit / file, args.output / file)
        write_json(args.output / "parameter_validation_chain.json", admission)
        env_path = args.output / "params/env.yaml"
        dump_yaml(str(env_path), cfg)
        if parent_env is not None:
            current_env = yaml.load(env_path.read_text(), Loader=yaml.BaseLoader)
            # Normalize only explicitly requested overrides in the expected parent configuration.
            if args.xy_tracking_weight is not None:
                parent_xy["weight"] = str(args.xy_tracking_weight)
            if args.yaw_tracking_weight is not None:
                parent_yaw["weight"] = str(args.yaw_tracking_weight)
            if args.backward_lateral_std is not None:
                parent_xy["params"].update(std_backward=str(args.backward_lateral_std), std_y=str(args.backward_lateral_std))
            if args.reduced_translation and not inherited_reduction:
                for field in ("ranges", "limit_ranges"):
                    for axis, bounds in REDUCED_RANGES.items():
                        old_bounds = parent_env["commands"]["base_velocity"][field][axis]
                        if tuple(map(float, old_bounds)) != (-.30, .30):
                            raise ValueError(f"Unexpected parent {field}.{axis} before range migration")
                        parent_env["commands"]["base_velocity"][field][axis] = [str(v) for v in bounds]
                for key in ("std_backward", "std_y"):
                    parent_xy["params"][key] = str(xy.params[key])
            if args.failure_cost is not None:
                parent_env["rewards"]["early_termination"]["weight"] = str(failure_cfg.weight)
            if args.check_only:
                parent_env["scene"]["num_envs"] = current_env["scene"]["num_envs"]
                parent_env["scene"]["terrain"]["num_envs"] = current_env["scene"]["terrain"]["num_envs"]
                parent_env["sim"]["device"] = current_env["sim"]["device"]
            if args.quiet_default_target and "quiet_default_target" not in parent_env["rewards"]:
                parent_env["rewards"]["quiet_default_target"] = current_env["rewards"]["quiet_default_target"]
            if args.base_yaw_weight is not None:
                parent_env["rewards"]["base_yaw"]["weight"] = str(args.base_yaw_weight)
            if args.global_joint_velocity or args.swing_velocity_scale is not None:
                parent_env["rewards"]["joint_vel"] = current_env["rewards"]["joint_vel"]
            if args.action_rate_weight is not None:
                parent_env["rewards"]["action_rate"]["weight"] = str(args.action_rate_weight)
            if args.measured_gait:
                for key in ("quiet_default_target", "quiet_measured_pose", "loaded_sole_slip", "feet_air_time"):
                    parent_env["rewards"][key] = current_env["rewards"][key]
            if args.v14_step_timing or args.dense_single_support:
                parent_env["rewards"]["feet_air_time"] = current_env["rewards"]["feet_air_time"]
            if args.quiet_target_change:
                parent_env["rewards"]["quiet_target_change"] = current_env["rewards"]["quiet_target_change"]
            if args.quiet_joint_vel:
                parent_env["rewards"]["quiet_joint_vel"] = current_env["rewards"]["quiet_joint_vel"]
            if args.active_start or args.timely_lift or args.prelift_pitch_deg is not None:
                parent_env["rewards"]["forward_start_lean"] = current_env["rewards"]["forward_start_lean"]
            if args.two_step_start or args.active_start or args.timely_lift:
                parent_env["commands"]["base_velocity"]["class_type"] = current_env["commands"]["base_velocity"]["class_type"]
                parent_env["rewards"]["first_two_steps"] = current_env["rewards"]["first_two_steps"]
            if args.forward_lateral_window:
                parent_xy["func"] = current_env["rewards"]["track_lin_vel_xy"]["func"]
            if args.forward_swing_progress:
                parent_env["rewards"]["first_two_steps"]["params"]["forward_swing_m"] = current_env["rewards"]["first_two_steps"]["params"]["forward_swing_m"]
            if args.six_cm_lift:
                parent_env["rewards"]["supported_swing_clearance"] = current_env["rewards"]["supported_swing_clearance"]
                parent_env["rewards"]["first_two_steps"]["params"].update(com_boundary_m="0.06", com_scale="0.3")
            if args.relax_swing_pitch_knee:
                parent_env["rewards"]["joint_deviation_legs"] = current_env["rewards"]["joint_deviation_legs"]
            if args.landing_load_transfer:
                parent_env["rewards"]["first_two_steps"]["params"]["handoff_lift_m"] = "0.03"
            if args.early_forward_landing:
                for key in ("early_landing_bonus", "early_full_m", "early_zero_m"):
                    parent_env["rewards"]["first_two_steps"]["params"][key] = current_env["rewards"]["first_two_steps"]["params"][key]
            if args.strong_start_drift:
                parent_env["rewards"]["first_two_steps"]["params"]["start_drift_free_m"] = "0.02"
            if args.forward_landing_time:
                parent_env["rewards"]["feet_air_time"]["params"]["exclude_forward"] = current_env["rewards"]["feet_air_time"]["params"]["exclude_forward"]
                parent_env["rewards"]["forward_landing_time"] = current_env["rewards"]["forward_landing_time"]
            if args.active_forward_stride:
                parent_env["rewards"]["first_two_steps"]["params"]["swing_target_s"] = "0.25"
                parent_env["rewards"]["forward_stride_landing"] = current_env["rewards"]["forward_stride_landing"]
            if args.quiet_action_smoothing or args.quiet_action_rate_weight is not None:
                parent_env["rewards"]["quiet_action_rate"] = current_env["rewards"]["quiet_action_rate"]
            if args.directional_exchange:
                parent_env["commands"]["base_velocity"]["class_type"] = current_env["commands"]["base_velocity"]["class_type"]
                for key in ("feet_air_time", "supported_swing_clearance", "directional_landing"):
                    parent_env["rewards"][key] = current_env["rewards"][key]
            if current_env != parent_env:
                raise ValueError("V16 continuation changed environment settings beyond the requested reward overrides")
        # Compare the effective run, including selectors and function names, with
        # the configuration archived from the original V14 marching training run.
        def active_rewards(path):
            terms = yaml.load(path.read_text(), Loader=yaml.BaseLoader)["rewards"]
            return {k: v for k, v in terms.items() if isinstance(v, dict) and float(v["weight"]) != 0}

        reference = active_rewards(V14_ENV)
        removed_terms = {"gait", "feet_clearance", "walk_symmetry", "alive"}
        actual_rewards = active_rewards(env_path)
        changed_terms = {"early_termination", "track_lin_vel_xy", "track_ang_vel_z"}
        if swing_velocity_scale is not None:
            changed_terms.add("joint_vel")
            term = env.reward_manager.get_term_cfg("joint_vel")
            assert [robot.joint_names[i] for i in term.params["asset_cfg"].joint_ids] == swing_joints
            sensor = env.scene.sensors["contact_forces"]
            assert [sensor.body_names[i] for i in term.params["sensor_cfg"].body_ids] == ["Link_R6", "Link_L6"]
            assert term.weight == -.001 and term.params["swing_scale"] == swing_velocity_scale
        if directional_exchange:
            changed_terms.add("directional_landing")
            assert env.reward_manager.get_term_cfg("feet_air_time").params["exclude_exchange"]
        if forward_landing_time:
            changed_terms.add("forward_landing_time")
            assert env.reward_manager.get_term_cfg("feet_air_time").params["exclude_forward"]
        if active_stride:
            changed_terms.add("forward_stride_landing")
        if quiet_smoothing:
            changed_terms.add("quiet_action_rate")
            assert env.reward_manager.get_term_cfg("quiet_action_rate").weight == quiet_rate_weight
        if relax_swing:
            term = env.reward_manager.get_term_cfg("joint_deviation_legs")
            assert [robot.joint_names[i] for i in term.params["asset_cfg"].joint_ids] == joints
            sensor = env.scene.sensors["contact_forces"]
            assert [sensor.body_names[i] for i in term.params["sensor_cfg"].body_ids] == ["Link_R6", "Link_L6"]
            assert term.weight * term.params["swing_scale"] == -.005
        if six_cm_lift:
            changed_terms.add("supported_swing_clearance")
        if active_start:
            changed_terms.add("forward_start_lean")
        if prelift_pitch_deg is not None:
            terms = env.reward_manager.active_terms
            assert terms.index("first_two_steps") < terms.index("forward_start_lean")
            lean = env.reward_manager.get_term_cfg("forward_start_lean")
            assert lean.weight == -.8 and lean.params["threshold_deg"] == prelift_pitch_deg
        if two_step:
            changed_terms.add("first_two_steps")
            assert isinstance(env.reward_manager.get_term_cfg("first_two_steps").func, FirstTwoSteps)
            assert isinstance(env.command_manager.get_term("base_velocity"), TwoStepCommand)
        if quiet_joint_vel:
            changed_terms.add("quiet_joint_vel")
            velocity_term = env.reward_manager.get_term_cfg("quiet_joint_vel")
            assert velocity_term.weight == -.0125 and velocity_term.params == dict(stop_buffer_s=.4, ramp_s=.3)
        if quiet_target_change:
            changed_terms.add("quiet_target_change")
            change = env.reward_manager.get_term_cfg("quiet_target_change")
            assert change.weight == -.5 and change.params == dict(stop_buffer_s=.4, ramp_s=.3, deadband_deg=2., scale_deg=10.)
        if measured_gait:
            changed_terms.update(("loaded_sole_slip", "quiet_measured_pose"))
            assert "quiet_default_target" not in actual_rewards
            assert cfg.rewards.feet_air_time.params["command_fraction"] == .1
            assert float(actual_rewards["loaded_sole_slip"]["weight"]) == -1.
            assert float(actual_rewards["quiet_measured_pose"]["weight"]) == 1.
        if quiet_target:
            changed_terms.add("quiet_default_target")
            term = env.reward_manager.get_term_cfg("quiet_default_target")
            assert term.func is quiet_default_target and term.weight == 1.
            assert term.params == dict(width_deg=8., stop_buffer_s=.4, ramp_s=.3)
        if reward_variant == LEGGEDLAB_RECIPE:
            removed_terms.update(("feet_x_distance", "feet_y_distance", "action_acc"))
            if not global_joint_velocity:
                removed_terms.add("joint_vel")
            leggedlab_weights = dict(feet_air_time=.15, fly=-1., feet_too_near=-2.,
                                     action_rate=expected_action_rate, joint_deviation_hip=-.15, joint_deviation_legs=-.02)
            changed_terms.update(leggedlab_weights)
            for name, weight in leggedlab_weights.items():
                assert float(actual_rewards[name]["weight"]) == weight, name
            assert cfg.scene.contact_forces.track_air_time
            if dense_single_support:
                from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.standing import biped_air_time
                term = env.reward_manager.get_term_cfg("feet_air_time")
                assert term.func is biped_air_time and term.params["recovered_only"]
            if aligned_timing:
                from unitree_rl_lab.tasks.locomotion.robots.w1196_v16.gait_update import MeasuredStepTiming
                term = env.reward_manager.get_term_cfg("feet_air_time")
                assert isinstance(term.func, MeasuredStepTiming)
                assert term.params["stance_s"] == .34 and term.params["swing_s"] == .26
            assert cfg.rewards.feet_air_time.params["threshold"] == .4
            assert cfg.rewards.fly.params["threshold"] == 1.
            assert math.isclose(cfg.rewards.feet_too_near.params["threshold"], .20)
            for name, numbers in (("joint_deviation_legs", (1, 4, 5, 6)),
                                  ("joint_deviation_hip", (2,)), ("joint_deviation_hip_yaw", (3,))):
                joint_ids = env.reward_manager.get_term_cfg(name).params["asset_cfg"].joint_ids
                expected_names = {f"joint_{side}{i}" for side in "LR" for i in numbers}
                assert {robot.joint_names[i] for i in joint_ids} == expected_names, name
        zero_weight_terms = set()
        assert env.reward_manager.get_term_cfg("base_yaw").weight == cfg.rewards.base_yaw.weight
        if cfg.rewards.base_yaw.weight == 0.:
            removed_terms.add("base_yaw")
            zero_weight_terms.add("base_yaw")
        else:
            assert actual_rewards["base_yaw"] == dict(reference["base_yaw"], weight=str(cfg.rewards.base_yaw.weight))
            changed_terms.add("base_yaw")
        assert set(actual_rewards) == (set(reference) - removed_terms) | changed_terms
        assert set(actual_rewards) | zero_weight_terms == set(env.reward_manager.active_terms)
        failure = env.reward_manager.get_term_cfg("early_termination")
        assert failure.func is early_termination and not failure.params
        # Live, failure, timeout, and a failed condition on the timeout frame.
        flags = SimpleNamespace(terminated=torch.tensor([False, True, False, True]),
                                time_outs=torch.tensor([False, False, True, True]))
        contribution = failure.func(SimpleNamespace(termination_manager=flags)) * failure.weight * env.step_dt
        torch.testing.assert_close(contribution, torch.tensor([0., -failure_cost, 0., 0.]))
        for name, actual_term in actual_rewards.items():
            if name == "early_termination":
                assert float(actual_term["weight"]) == failure.weight, name
                continue
            if name not in changed_terms:
                assert actual_term == reference[name], name
        track_linear = tracking_xy_yaw_frame if reward_variant == LEGGEDLAB_RECIPE else tracking_xy
        if forward_window:
            track_linear = ForwardWindowTracking
        track_angular = tracking_yaw_world if reward_variant == LEGGEDLAB_RECIPE else tracking_yaw
        for name, func, weight, params in (
            ("track_lin_vel_xy", track_linear, tracking["xy_weight"], tracking["xy_width_m_s"]),
            ("track_ang_vel_z", track_angular, tracking["yaw_weight"], {"std": tracking["yaw_width_rad_s"]}),
        ):
            term = env.reward_manager.get_term_cfg(name)
            actual_func = type(term.func) if isinstance(func, type) else term.func
            assert actual_func is func and term.weight == weight and term.params == params, name
            saved_term = actual_rewards[name]
            assert float(saved_term["weight"]) == weight and saved_term["func"] == f"{func.__module__}:{func.__name__}", name
            assert {k: float(v) for k, v in saved_term["params"].items()} == params, name
        dump_yaml(str(args.output / "params/agent.yaml"), agent)
        if args.checkpoint:
            parent_agent = yaml.load((parent_run / "params/agent.yaml").read_text(), Loader=yaml.BaseLoader)
            current_agent = yaml.load((args.output / "params/agent.yaml").read_text(), Loader=yaml.BaseLoader)
            parent_agent["max_iterations"] = current_agent["max_iterations"]
            if args.check_only:
                parent_agent["device"] = current_agent["device"]
            if parent_agent != current_agent:
                raise ValueError("PPO configuration differs from the V16 checkpoint's configuration")
        export_deploy_cfg(env, str(args.output), policy_action_clip=agent.clip_actions)
        dep_path = args.output / "params/deploy.yaml"
        deploy = yaml.safe_load(dep_path.read_text())
        assert deploy["observations"]["gait_phase"]["params"]["constant_zero"] is True
        if reduced:
            for axis, bounds in REDUCED_RANGES.items():
                assert tuple(deploy["commands"]["base_velocity"]["ranges"][axis]) == bounds

        for name, group in deploy["actuators"].items():
            nominal = physics["joints"][name]["command_delay_steps"]
            group.update(torque_model="dc_motor", saturation_effort=float(robot.actuators[name]._saturation_effort),
                         delay=[nominal + delta for delta in cfg.pace_extra_delay_steps])
        deploy.update(
            command_delay_steps={n: physics["joints"][n.removeprefix("joint_")]["command_delay_steps"] for n in deploy["joint_names"]},
            pace_parameters_sha256=admission["parameters_sha256"], pace_model=physics["model_type"],
            delay_mode="command", command_delay_randomization=delay_randomization_contract(cfg),
            encoder_zero_bias_randomization=bias_contract, encoder_zero_bias=False,
            sim2sim_delay_default="fitted_nominal_without_extra", sim2sim_zero_bias_default="zero",
            torque_speed_envelope=physics["torque_speed_envelope"],
        )
        vectors, _ = load_pace_parameters(deploy, fit_path)
        for field, attribute in (("armature", "default_joint_armature"), ("friction", "default_joint_friction_coeff"),
                                 ("dynamic_friction", "default_joint_dynamic_friction_coeff"),
                                 ("viscous_friction", "default_joint_viscous_friction_coeff")):
            initialized = getattr(robot.data, attribute)[0]
            indices = [robot.joint_names.index(n) for n in deploy["joint_names"]]
            torch.testing.assert_close(initialized[indices], initialized.new_tensor(vectors[field]))
        deploy.update(vectors)
        dep_path.write_text(yaml.safe_dump(deploy, sort_keys=False))
        module = Path(inspect.getfile(W1196V16EnvCfg)).resolve().parent
        sources = [Path(__file__).resolve(), *sorted(module.glob("*.py"))]
        if start_curriculum is not None:
            sources.append(Path(inspect.getfile(StartCurriculum)))
        if measured_gait:
            from w1196_v12.sole_geometry import read_soles
            sources += [Path(inspect.getfile(configure_measured_gait)), Path(inspect.getfile(read_soles))]
        if args.checkpoint:
            sources.append(Path(inspect.getfile(restore)).resolve())
        source_hashes = {}
        for source in sources:
            relative = source.relative_to(ROOT)
            target = args.output / "sources" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            source_hashes[str(relative)] = digest(target)
        write_json(args.output / "provenance.json", dict(
            experiment_version="v16", reward_variant=reward_variant, task=TASK,
            directional_exchange=bool(directional_exchange), early_forward_landing=bool(early_forward_landing), prelift_pitch_deg=prelift_pitch_deg, landing_load_transfer=bool(landing_transfer), active_forward_stride=bool(active_stride), forward_landing_time=bool(forward_landing_time), strong_start_drift=bool(strong_start),
            quiet_action_smoothing=bool(quiet_smoothing),
            initialization="resume" if continuation else "scratch",
            loaded_checkpoint=str(args.checkpoint) if args.checkpoint else None,
            teacher=None, handoff_bank=None, first_iteration=first_iteration,
            optimizer_state_entries_at_start=len(runner.alg.optimizer.state),
            actor_input_dimension=705, actor_action_dimension=12, phase_inputs="constant_zero",
            seed=cfg.seed, num_envs=env.num_envs, save_interval=agent.save_interval,
            configured_zero_command_fraction=expected, initial_observed_zero_command_fraction=initial_command_fraction,
            command_sampling=dict(class_name=cmd.class_type.__name__, resampling_time_range_s=cmd.resampling_time_range,
                                  heading_command=cmd.heading_command, rel_heading_envs=cmd.rel_heading_envs,
                                  heading_control_stiffness=cmd.heading_control_stiffness),
            last_planned_iteration=args.last_iteration, parameter_validation_chain=admission,
            command_ranges=deploy["commands"]["base_velocity"]["ranges"],
            command_profile=REDUCED_TRANSLATION if reduced else None,
            initial_std=(runner.alg.policy.std.detach().tolist() if continuation else agent.policy.init_noise_std),
            xy_tracking_weight=xy.weight, yaw_tracking_weight=yaw.weight, tracking=tracking,
            forward_lateral_window_s=ForwardWindowTracking.window_s if forward_window else None,
            base_yaw_weight=cfg.rewards.base_yaw.weight, measured_gait=measured_gait, v14_step_timing=aligned_timing,
            prelift_curriculum_evaluations=str(args.prelift_evaluations) if start_curriculum else None,
            timely_lift=timely_lift, active_start=active_start, two_step_start=two_step, action_rate_weight=cfg.rewards.action_rate.weight, dense_single_support=dense_single_support,
            quiet_target_change=quiet_target_change, quiet_joint_vel=quiet_joint_vel,
            exploration_std_bounds=agent.exploration_std_bounds, pace_sha256=cfg.pace_parameters_sha256,
            actuator_class=PaceDCMotor.__module__ + "." + PaceDCMotor.__name__, randomization_profile="per_joint",
            source_sha256=source_hashes, active_rewards=env.reward_manager.active_terms,
            reward_reference_path=str(V14_ENV.relative_to(ROOT)), reward_reference_sha256=digest(V14_ENV),
            leggedlab_reference_commit=LEGGEDLAB_COMMIT if reward_variant == LEGGEDLAB_RECIPE else None,
            early_termination=dict(weight=failure.weight, control_dt=env.step_dt,
                                   reward_per_failure=failure.weight * env.step_dt, reward_at_timeout=0.),
            command_delay_randomization=deploy["command_delay_randomization"], encoder_zero_bias_randomization=bias_contract,
        ))
        print(f"[V16 VERIFIED] {env.num_envs} envs; first iteration {first_iteration}; "
              f"tracking {tracking}; 705 -> 12, zero phase; {args.output}", flush=True)
        if args.check_only:
            return
        proc = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()
        write_json(args.output / "runtime.json", dict(pid=os.getpid(), boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                                                       start_ticks=proc[19]))
        runner.learn(num_learning_iterations=agent.max_iterations - first_iteration, init_at_random_ep_len=False)
        assert runner.current_learning_iteration == args.last_iteration
        write_json(args.output / "completed.json", dict(last_iteration=runner.current_learning_iteration))
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    admission = verify_inputs(*(args.fit / n for n in FIT_FILES), paired=True)
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    try:
        main(args, admission)
    except BaseException:
        write_json(args.output / "failure.json", {"error": traceback.format_exc()})
        raise
    finally:
        app.close()
