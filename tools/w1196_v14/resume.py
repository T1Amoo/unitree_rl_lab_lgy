"""Verify a V14 restart against the fitted dynamics and resolved settings of its parent."""
import hashlib
import json
import math
from pathlib import Path

import yaml


USD = Path("source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196/w1196.usd")
USD_SHA256 = "9cfdc8afd4021a73bb1430642c72e6b7499bd8a68b964cf62c9b7958c073fa4e"

DIRECTIONAL_TRACKING = {"std": .25, "std_backward": .15, "std_y": .15}
DIRECTIONAL_CLEARANCE_WEIGHT = 1.15
LATERAL_PROFILE = "directional_clearance_lateral_gap"
LATERAL_GAP4_PROFILE = "directional_clearance_lateral_gap4"
LATERAL_GAP3_PROFILE = "directional_clearance_lateral025_gap3"
LATERAL_RAMP_PROFILE = "directional_clearance_lateral025_ramp3to2"
GAP4_COST = dict(margin=.04, critical_margin=.02, critical_scale=1.5, full_weight_vy=.05)
GAP4_VY = (-.15, .15)
# Shape the cost before the 3 cm target and before the 2 cm acceptance floor.
GAP3_COST = dict(margin=.04, critical_margin=.025, critical_scale=6., full_weight_vy=.05)
# From 3 to 2 cm the first quadratic rises from zero to one.
RAMP_COST = dict(margin=.03, critical_margin=.02, ramp_width=.01, critical_scale=4., full_weight_vy=.05)
GAP3_VY = (-.25, .25)
MIXED_COSTS = {LATERAL_GAP4_PROFILE: GAP4_COST, LATERAL_GAP3_PROFILE: GAP3_COST,
               LATERAL_RAMP_PROFILE: RAMP_COST}
LATERAL_BOUNDS = {LATERAL_GAP4_PROFILE: GAP4_VY, LATERAL_GAP3_PROFILE: GAP3_VY,
                  LATERAL_RAMP_PROFILE: GAP3_VY}
LATERAL_PROFILES = (LATERAL_PROFILE, *MIXED_COSTS)
WALKING_PROFILES = ("directional_clearance", *LATERAL_PROFILES)


def heading_enabled(source_dir, requested=False):
    if requested or source_dir is None:
        return bool(requested)
    return json.loads((source_dir / "v14_contract.json").read_text()).get("heading_command", False)


def configure_heading(cmd):
    cmd.heading_command = True
    cmd.rel_heading_envs = 1.0
    cmd.heading_control_stiffness = 0.5
    cmd.ranges.heading = cmd.limit_ranges.heading = (-math.pi, math.pi)


def resolve_walking_reward_profile(source_dir, requested):
    previous = None
    if source_dir is not None:
        source = json.loads((source_dir / "v14_contract.json").read_text())
        previous = source.get("walking_reward_profile")
    if any(value not in (None, *WALKING_PROFILES) for value in (previous, requested)):
        raise ValueError("Unknown V14 walking reward profile")
    return requested or previous


def configure_walking_rewards(cfg, contract, profile):
    if profile is not None:
        if profile not in WALKING_PROFILES or contract["variant"] != "marching":
            raise ValueError("Directional walking rewards require the marching expert")
        cfg.rewards.track_lin_vel_xy.params.update(DIRECTIONAL_TRACKING)
        cfg.rewards.feet_clearance.weight = DIRECTIONAL_CLEARANCE_WEIGHT
        contract.update(walking_reward_profile=profile, clearance_weight=DIRECTIONAL_CLEARANCE_WEIGHT)
        if profile in LATERAL_PROFILES:
            from isaaclab.managers import RewardTermCfg
            from unitree_rl_lab.tasks.locomotion.robots.w1196_v14.lateral_clearance import (
                lateral_sole_gap, mixed_lateral_sole_gap,
            )

            feet = cfg.rewards.feet_x_distance.params["asset_cfg"].copy()
            if profile in MIXED_COSTS:
                command = cfg.commands.base_velocity
                command.ranges.lin_vel_y = command.limit_ranges.lin_vel_y = LATERAL_BOUNDS[profile]
                contract["command_ranges"]["vy"] = LATERAL_BOUNDS[profile]
                cfg.rewards.lateral_sole_gap = RewardTermCfg(func=mixed_lateral_sole_gap, weight=-1.,
                                                             params={"asset_cfg": feet, **MIXED_COSTS[profile]})
            else:
                cfg.rewards.lateral_sole_gap = RewardTermCfg(func=lateral_sole_gap, weight=-.5,
                                                             params={"asset_cfg": feet, "margin": .02})


def learn_until_stopped(runner, milestone_interval):
    """Continue the same PPO runner and simulated episodes through each milestone."""
    if milestone_interval < 1:
        raise ValueError("A training milestone must have a positive iteration number")
    milestone = milestone_interval
    while milestone < runner.current_learning_iteration:
        milestone += milestone_interval
    randomize_episode_ages = True
    while True:
        first = runner.current_learning_iteration
        runner.learn(num_learning_iterations=milestone - first + 1,
                     init_at_random_ep_len=randomize_episode_ages)
        if runner.current_learning_iteration != milestone:
            raise RuntimeError("RSL-RL returned before the requested training milestone")
        print(f"[V14] Saved milestone {milestone}; continuing the same PPO run", flush=True)
        # learn() ends with the last completed index but starts from the supplied
        # index inclusively. The PPO optimizer and live environment remain in place.
        runner.current_learning_iteration = milestone + 1
        randomize_episode_ages = False
        milestone += milestone_interval


def _target_delay_profile(source_profile, requested):
    profiles = ("colleague", "per_joint")
    if requested is not None and requested not in profiles:
        raise ValueError(f"Unknown V14 delay profile: {requested}")
    if source_profile is None:
        return requested or "per_joint"
    if source_profile not in profiles:
        raise ValueError(f"Unknown V14 source delay profile: {source_profile}")
    if source_profile == "per_joint" and requested == "colleague":
        raise ValueError("Switching V14 from independent joint delays back to grouped delays is unsupported")
    return requested or source_profile


def _source_delay_profile(provenance, source_env):
    profile = provenance["randomization_profile"]
    if profile != source_env["pace_randomization_profile"]:
        raise ValueError("V14 delay profile differs between source provenance and environment")
    # Before the profile was versioned, V14 sampled the two colleague delay groups.
    if provenance["v14_contract"].get("delay_profile", "colleague") != profile:
        raise ValueError("V14 delay profile differs from the source contract")
    return profile


def resolve_delay_profile(checkpoint=None, requested=None):
    """Resolve new runs and explicit forward migration without relabeling old checkpoints."""
    if checkpoint is None:
        return _target_delay_profile(None, requested)
    source = Path(checkpoint).parent
    provenance = json.loads((source / "provenance.json").read_text())
    env = yaml.load((source / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    return _target_delay_profile(_source_delay_profile(provenance, env), requested)


def _env_bias_params(config):
    return config.get("events", {}).get("joint_zero_bias", {}).get("params", {})


def _bias_degrees(value):
    if value is None:
        return None
    degrees = float(value)
    if degrees not in (0.5, 1.0):
        raise ValueError(f"Unsupported W1196 joint zero bias: {value} degrees")
    return degrees


def resolve_j6_only(source_dir=None, requested=False):
    if source_dir is None:
        return requested
    parent = json.loads((source_dir / "v14_contract.json").read_text())
    return requested or parent.get("j6_only_zero_bias", False)


def _configured_bias_degrees(params):
    if params.get("asset_cfg", {}).get("joint_names") != [".*6"]:
        return _bias_degrees(params.get("other_joint_bias_deg"))
    lower, upper = map(float, params["bias_range"])
    degrees = _bias_degrees(math.degrees(upper))
    if lower != -upper or "other_joint_bias_deg" in params:
        raise ValueError("Unexpected encoder bias outside the J6-only profile")
    return degrees


def resolve_bias_degrees(checkpoint=None, requested=None):
    requested = _bias_degrees(requested)
    if checkpoint is None:
        return requested
    source = Path(checkpoint).parent
    metadata = json.loads((source / "provenance.json").read_text())["v14_contract"]
    config = yaml.load((source / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    params = _env_bias_params(config)
    j6_only = params.get("asset_cfg", {}).get("joint_names") == [".*6"]
    previous = _configured_bias_degrees(params)
    if previous != metadata.get("other_joint_bias_deg") or j6_only != metadata.get("j6_only_zero_bias", False):
        raise ValueError("Source encoder zero bias differs between its environment and provenance")
    return previous if requested is None else requested


def verify_source(checkpoint, provenance, admission, contract, iteration, *, v17_parent=False,
                  requested_delay_profile=None, requested_bias_deg=None, requested_reward_profile=None,
                  requested_j6_only=False, requested_heading=False):
    source = checkpoint.parent
    marching = contract.get("variant") == "marching"
    expected_task = "Unitree-W1196-Marching-V14-PACE-DC" if marching else "Unitree-W1196-Velocity-V14-PACE-DC"
    version = "v17" if v17_parent else "v14"
    if v17_parent:
        expected_task = "Unitree-W1196-Marching-V17-PACE-DC"
    if provenance["experiment_version"] != version or provenance["task"] != expected_task:
        raise ValueError("Expected a V14 paired-actuator walking checkpoint")
    if checkpoint.name != f"model_{iteration}.pt":
        raise ValueError("The source checkpoint name differs from its saved iteration")
    # Normalize the newly configured tuples in the same way as the archived JSON.
    contract = json.loads(json.dumps(contract))
    archived = json.loads((source / "v14_contract.json").read_text())
    if archived != provenance["v14_contract"]:
        raise ValueError("Archived V14 contract differs from source provenance")
    source_env = yaml.load((source / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    source_profile = _source_delay_profile(provenance, source_env)
    target_profile = _target_delay_profile(source_profile, requested_delay_profile)
    if contract.pop("delay_profile", None) != target_profile:
        raise ValueError("Resolved V14 delay profile does not match the requested continuation")
    archived.pop("delay_profile", None)
    if contract.pop("other_joint_bias_deg", None) != resolve_bias_degrees(checkpoint, requested_bias_deg):
        raise ValueError("Unexpected change to V14 encoder zero bias")
    archived.pop("other_joint_bias_deg", None)
    if contract.pop("j6_only_zero_bias", False) != resolve_j6_only(source, requested_j6_only):
        raise ValueError("Unexpected change to the V14 encoder joint selector")
    archived.pop("j6_only_zero_bias", None)
    if contract.pop("heading_command", False) != (archived.pop("heading_command", False) or requested_heading):
        raise ValueError("Unexpected V14 heading command mode")
    source_rewards = archived.pop("walking_reward_profile", None)
    target_rewards = contract.pop("walking_reward_profile", None)
    if target_rewards != resolve_walking_reward_profile(source, requested_reward_profile):
        raise ValueError("Unexpected V14 walking reward profile")
    if target_rewards:
        if not marching or contract.pop("clearance_weight") != DIRECTIONAL_CLEARANCE_WEIGHT:
            raise ValueError("Unexpected V14 swing clearance weight")
        if archived.pop("clearance_weight") != (DIRECTIONAL_CLEARANCE_WEIGHT if source_rewards else 1.):
            raise ValueError("Source V14 swing clearance weight differs from its profile")
    if source_rewards in LATERAL_BOUNDS or target_rewards in LATERAL_BOUNDS:
        for item, profile in ((archived, source_rewards), (contract, target_rewards)):
            expected = LATERAL_BOUNDS.get(profile, (-.3, .3))
            if tuple(item["command_ranges"].pop("vy")) != expected:
                raise ValueError("Unexpected lateral command range in V14 contract")
    if contract != archived:
        raise ValueError("V14 command, symmetry or disturbance contract differs from the source")
    for key in ("parameters_sha256", "validation_sha256", "selection_sha256"):
        if provenance["parameter_validation_chain"][key] != admission[key]:
            raise ValueError(f"Changed V14 fitted actuator evidence: {key}")
    physics = json.loads((source / "v14_runtime_verified.json").read_text())
    required = ["matched_nominal_joint_physics", "flat_only"]
    required.extend(["phase_continuous_at_zero", "same_rewards_zero_and_moving"] if marching else
                    ["phase_gate_export", "displaced_anchor_generates_force_without_writing_root_pose"])
    if not all(physics[k] for k in required):
        raise ValueError("Missing runtime proof of V14 physics or phase gating in the source run")


def verify_configs(source, output, num_envs, *, v17=False, millisecond=False, align_feet=False, heading_gain=None, requested_delay_profile=None, requested_bias_deg=None,
                   requested_reward_profile=None, requested_j6_only=False, requested_heading=False):
    changes = {}
    reward_changed = False
    heading_changed = False
    expected_env = str(num_envs)
    for name in ("env", "agent"):
        path = Path("params", name + ".yaml")
        old, new = (yaml.load((folder / path).read_text(), Loader=yaml.BaseLoader) for folder in (source, output))
        if heading_gain is not None:
            if name == "env":
                src, dst = (cfg["commands"]["base_velocity"] for cfg in (old, new))
                assert v17 and millisecond and align_feet and dst["heading_command"] == "true"
                assert dst["class_type"].endswith(":BidirectionalStraightCommand")
                assert new["scene"]["num_envs"] == expected_env
                assert float(dst["heading_control_stiffness"]) == heading_gain
                changes["env.commands.base_velocity.heading_control_stiffness"] = [
                    src["heading_control_stiffness"], dst["heading_control_stiffness"]]
                dst["heading_control_stiffness"] = src["heading_control_stiffness"]
            else:
                restored = json.loads((output / "continuation_provenance.json").read_text())
                checkpoint = Path(restored["source_checkpoint"])
                assert checkpoint.parent.resolve() == source.resolve() and new["resume"] == "true"
                assert new["load_run"] == source.name and new["load_checkpoint"] == checkpoint.name
                for key in ("run_name", "load_run", "load_checkpoint"):
                    changes["agent." + key] = [old.pop(key), new.pop(key)]
            if old != new:
                fields = [key for key in old.keys() | new.keys() if old.get(key) != new.get(key)]
                raise ValueError(f"Heading-only continuation changed other {name} fields: {fields}")
            continue
        if v17 and name == "agent":
            assert new["experiment_name"] == "w1196_v17_marching"
            changes["agent.experiment_name"] = [old["experiment_name"], new["experiment_name"]]
            new["experiment_name"] = old["experiment_name"]
        if millisecond and not align_feet and name == "env":
            assert v17
            for old_group, new_group, field, original, revised in (
                (old["sim"], new["sim"], "dt", "0.005", "0.001"),
                (old["sim"], new["sim"], "render_interval", "4", "20"),
                (old, new, "decimation", "4", "20"),
                (old, new, "pace_extra_delay_steps", ["0", "4"], ["0", "20"]),
            ):
                assert old_group[field] == original and new_group[field] == revised, field
                changes["env." + field] = [original, revised]
                new_group[field] = original
            for joint, motor in new["scene"]["robot"]["actuators"].items():
                original = old["scene"]["robot"]["actuators"][joint]["max_delay"]
                assert int(motor["max_delay"]) == 5 * int(original)
                motor["max_delay"] = original
        if align_feet and name == "env":
            assert v17 and millisecond
            term = new["rewards"].pop("straight_foot_alignment")
            assert term["func"].endswith(":straight_foot_alignment") and term["weight"] == "-0.35"
            assert term["params"] == dict(asset_cfg=old["rewards"]["feet_clearance"]["params"]["asset_cfg"],
                                           tolerance_deg="2.0", scale_deg="6.0")
            cls = new["commands"]["base_velocity"]["class_type"]
            assert cls.endswith(":BidirectionalStraightCommand")
            assert old["commands"]["base_velocity"]["class_type"].endswith(":StraightMarchingCommand")
            changes["env.rewards.straight_foot_alignment"] = term
            changes["env.commands.class_type"] = cls
            new["commands"]["base_velocity"]["class_type"] = old["commands"]["base_velocity"]["class_type"]
        if v17 and not align_feet and name == "env":
            commands = new["commands"]["base_velocity"]
            assert commands["class_type"].endswith(":StraightMarchingCommand")
            changes["env.commands.class_type"] = commands["class_type"]
            commands["class_type"] = old["commands"]["base_velocity"]["class_type"]
            c = new["rewards"]["feet_clearance"]
            original = old["rewards"]["feet_clearance"]
            assert c["func"].endswith(":sole_clearance") and c["params"]["target_height"] == "0.035"
            assert c["params"]["asset_cfg"] == original["params"]["asset_cfg"]
            changes["env.rewards.clearance"] = [original["func"], c["func"]]
            c.update(func=original["func"], params=original["params"].copy())
            h = new["rewards"].pop("straight_heading")
            assert h["func"].endswith(":straight_heading") and float(h["weight"]) == -.35
            changes["env.rewards.straight_heading"] = h
        if name == "agent":
            metadata = ("max_iterations", "run_name", "load_run", "load_checkpoint", "resume")
            for key in metadata:
                before, after = old.pop(key), new.pop(key)
                if before != after:
                    changes["agent." + key] = [before, after]
        else:
            source_contract = json.loads((source / "v14_contract.json").read_text())
            old_heading = source_contract.get("heading_command", False)
            heading_changed = requested_heading and not old_heading
            if old_heading or requested_heading:
                for config, enabled in ((old, old_heading), (new, True)):
                    c = config["commands"]["base_velocity"]
                    expected = {"heading_command": "true" if enabled else "false",
                                "heading_control_stiffness": "0.5" if enabled else "1.0",
                                "rel_heading_envs": "1.0" if enabled else "0.0"}
                    for k, value in expected.items():
                        if c[k] != value:
                            raise ValueError(f"Unexpected {k}: {c[k]}")
                    for group in ("ranges", "limit_ranges"):
                        h = c[group]["heading"]
                        expected_heading = [str(-math.pi), str(math.pi)] if enabled else "null"
                        if h != expected_heading:
                            raise ValueError("Unexpected heading target range")
                if heading_changed:
                    src = old["commands"]["base_velocity"]
                    dst = new["commands"]["base_velocity"]
                    for key in ("heading_command", "heading_control_stiffness", "rel_heading_envs"):
                        changes["env.commands.base_velocity." + key] = [src.pop(key), dst.pop(key)]
                    for group in ("ranges", "limit_ranges"):
                        changes["env.commands.base_velocity." + group + ".heading"] = [
                            src[group].pop("heading"), dst[group].pop("heading")]
            old_profile = source_contract.get("walking_reward_profile")
            target_reward_profile = resolve_walking_reward_profile(source, requested_reward_profile)
            if target_reward_profile:
                for config, profile in ((old, old_profile), (new, target_reward_profile)):
                    terms = config["rewards"]
                    lateral = terms.get("lateral_sole_gap")
                    if profile in LATERAL_PROFILES:
                        mixed = profile in MIXED_COSTS
                        func = "mixed_lateral_sole_gap" if mixed else "lateral_sole_gap"
                        params = {k: str(v) for k, v in MIXED_COSTS.get(profile, {"margin": .02}).items()}
                        if lateral != {
                            "func": "unitree_rl_lab.tasks.locomotion.robots.w1196_v14.lateral_clearance:" + func,
                            "weight": "-1.0" if mixed else "-0.5",
                            "params": {**params, "asset_cfg": terms["feet_x_distance"]["params"]["asset_cfg"]},
                        }:
                            raise ValueError("Unexpected V14 lateral sole clearance geometry or cost")
                    elif lateral is not None:
                        raise ValueError("Unrequested V14 lateral sole clearance reward")
                    tracking = terms["track_lin_vel_xy"]
                    widths = {k: float(v) for k, v in tracking["params"].items()}
                    if widths != (DIRECTIONAL_TRACKING if profile else {}) or float(tracking["weight"]) != 1.:
                        raise ValueError("Unexpected V14 linear velocity tracking reward")
                    if float(terms["feet_clearance"]["weight"]) != (DIRECTIONAL_CLEARANCE_WEIGHT if profile else 1.):
                        raise ValueError("Unexpected V14 swing clearance reward")
                reward_changed = old_profile != target_reward_profile
                if reward_changed:
                    for term, field in (("track_lin_vel_xy", "params"), ("feet_clearance", "weight")):
                        before = old["rewards"][term].pop(field)
                        after = new["rewards"][term].pop(field)
                        if before != after:
                            changes[f"env.rewards.{term}.{field}"] = [before, after]
                    if target_reward_profile in LATERAL_PROFILES or old_profile in LATERAL_PROFILES:
                        changes["env.rewards.lateral_sole_gap"] = [
                            old["rewards"].pop("lateral_sole_gap", None), new["rewards"].pop("lateral_sole_gap", None)]
            if old_profile in LATERAL_BOUNDS or target_reward_profile in LATERAL_BOUNDS:
                for field in ("ranges", "limit_ranges"):
                    pair = []
                    for config, profile in ((old, old_profile), (new, target_reward_profile)):
                        vy = config["commands"]["base_velocity"][field].pop("lin_vel_y")
                        expected = LATERAL_BOUNDS.get(profile, (-.3, .3))
                        if tuple(map(float, vy)) != expected:
                            raise ValueError(f"Unexpected V14 lateral command {field}")
                        pair.append(vy)
                    if pair[0] != pair[1]:
                        changes[f"env.commands.base_velocity.{field}.lin_vel_y"] = pair
            source_profile = old.pop("pace_randomization_profile")
            target_profile = new.pop("pace_randomization_profile")
            if target_profile != _target_delay_profile(source_profile, requested_delay_profile):
                raise ValueError("Unexpected change to env.pace_randomization_profile")
            if target_profile != source_profile:
                changes["env.pace_randomization_profile"] = [source_profile, target_profile]
            before_params, after_params = _env_bias_params(old), _env_bias_params(new)
            old_bias, new_bias = map(_configured_bias_degrees, (before_params, after_params))
            expected_bias = old_bias if requested_bias_deg is None else _bias_degrees(requested_bias_deg)
            if new_bias != expected_bias:
                raise ValueError("Unexpected change to env.events.joint_zero_bias")
            old_j6_only = source_contract.get("j6_only_zero_bias", False)
            new_j6_only = resolve_j6_only(source, requested_j6_only)
            if new_j6_only:
                for params, limit, j6_only in ((before_params, old_bias, old_j6_only),
                                               (after_params, new_bias, new_j6_only)):
                    names = [".*6"] if j6_only else [".*5"]
                    bound = math.radians(limit) if j6_only else .05
                    if (params["asset_cfg"]["joint_names"] != names
                            or list(map(float, params["bias_range"])) != [-bound, bound]):
                        raise ValueError("Unexpected V14 encoder joint selector or range")
                for group, field, before, after in (
                    ("asset_cfg.", "joint_names", before_params["asset_cfg"], after_params["asset_cfg"]),
                    ("", "bias_range", before_params, after_params),
                ):
                    left, right = before.pop(field), after.pop(field)
                    if left != right:
                        changes["env.events.joint_zero_bias.params." + group + field] = [left, right]
            bias_key = "other_joint_bias_deg"
            left, right = (_bias_degrees(params.pop(bias_key, None)) for params in (before_params, after_params))
            if left != right:
                changes["env.events.joint_zero_bias.params." + bias_key] = [left, right]
            for before_group, after_group, label in (
                (old["scene"], new["scene"], "scene"),
                (old["scene"]["terrain"], new["scene"]["terrain"], "scene.terrain"),
            ):
                before, after = before_group.pop("num_envs"), after_group.pop("num_envs")
                if after != expected_env:
                    raise ValueError(f"{label} has an unexpected environment count: {after}")
                if before != after:
                    changes[label + ".num_envs"] = [before, after]
            before = Path(old["scene"]["robot"]["spawn"].pop("usd_path"))
            after = Path(new["scene"]["robot"]["spawn"].pop("usd_path"))
            if (not before.is_absolute() or not before.as_posix().endswith("/" + USD.as_posix())
                    or not after.as_posix().endswith("/" + USD.as_posix())
                    or hashlib.sha256(after.read_bytes()).hexdigest() != USD_SHA256):
                raise ValueError(f"Unexpected W1196 model at {after}")
            if before != after:
                changes["env.scene.robot.spawn.usd_path"] = [str(before), str(after)]
        if old != new:
            fields = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            raise ValueError(f"Changed {name} configuration groups on V14 migration: {fields}")
    if heading_gain is not None:
        return dict(matched=True, differences=changes, all_other_environment_and_ppo_settings_equal=True)
    return dict(matched=True, differences=changes, usd_sha256=USD_SHA256,
                source_delay_profile=source_profile, target_delay_profile=target_profile,
                delay_profile_changed=source_profile != target_profile,
                seed_rewards_commands_terminations_symmetry_and_ppo_equal=not (reward_changed or heading_changed),
                seed_rewards_commands_terminations_symmetry_domain_randomization_and_ppo_equal=(
                    not (reward_changed or heading_changed) and source_profile == target_profile and old_bias == new_bias and old_j6_only == new_j6_only))
