"""Compare a V8 76600 continuation's resolved Isaac/PPO settings against its source run."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import yaml


SOURCE_HASHES = {
    "model_76600.pt": "32be3fe803e03b3fcc122df5eaeafd57870c345afd84c61d5fd9fa7a71027588",
    "params/env.yaml": "9fc8e0ff9cfbed71430835bded45c2f9602b49aca9aa1454982849945ea5c899",
    "params/agent.yaml": "ceefbb16387db23e4a57a71d8ea9d6a3d764139dbc65c198122a2f1a08ec11bb",
    "pace_parameters.json": "f11997013e1637b77ccf5d082be33fcea7ae5b92cf3004d08353c577ebe08419",
    "pace_replay_validation.json": "0ba87f99f0d89753cd6e17e38a7310f5a99e9997abc5d8c183610a22347aef1d",
    "pace_selection.json": "9319c1f955a283f3107b656338ca13bb4290ab195249ea44d5d516b11bff3a51",
}
BASE_SAMPLER = "isaaclab.envs.mdp.commands.velocity_command:UniformVelocityCommand"
BALANCED_SAMPLER = "w1196_v8.balanced_cruise:BalancedCruiseCommand"
MISSING = object()


class ConfigLoader(yaml.SafeLoader):
    """Accept only the tuple and literal slice tags emitted by Isaac configuration export."""


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple",
                             lambda loader, node: tuple(loader.construct_sequence(node, deep=True)))
ConfigLoader.add_constructor("tag:yaml.org,2002:python/object/apply:builtins.slice",
                             lambda loader, node: {"literal_slice": loader.construct_sequence(node, deep=True)})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_trial_source(checkpoint, iteration, arm, checkpoint_hash):
    """Accept the shared historical parent or a later checkpoint of this same arm."""
    if checkpoint.name != f"model_{iteration}.pt":
        raise ValueError("Checkpoint filename and saved iteration disagree")
    root_hash = SOURCE_HASHES["model_76600.pt"]
    if iteration == 76600:
        if checkpoint_hash != root_hash:
            raise ValueError("Historical 76600 checkpoint hash mismatch")
        return
    parent = json.loads((checkpoint.parent / "provenance.json").read_text())
    receipt = parent["continuation"]
    ancestor = (receipt["source_checkpoint_sha256"] if receipt["source_iteration"] == 76600
                else receipt.get("reference_76600_sha256"))
    if (ancestor != root_hash or parent["experiment_variant"] != f"flat_stand_pose_{arm}_76600"
            or receipt["reference_76600_sampling_trial"] != arm
            or not receipt["source_iteration"] < iteration < receipt["target_global_iterations"]):
        raise ValueError(f"{checkpoint} is not a checkpoint of the {arm} trial from historical 76600")


def differences(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            yield from differences(a.get(key, MISSING), b.get(key, MISSING), f"{path}/{key}")
    elif a != b or type(a) is not type(b):
        record = {"path": path}
        if a is not MISSING:
            record["historical"] = a
        if b is not MISSING:
            record["current"] = b
        yield record


def check(run, source, arm, expected_envs=4096):
    previous = json.loads((run / "continuation_provenance.json").read_text())
    sampled = json.loads((run / "sampling_trial_verified.json").read_text())
    history = {name: digest(source / name) for name in SOURCE_HASHES}
    frozen = {name: digest(run / name) for name in SOURCE_HASHES if name.startswith("pace_")}
    checks = {f"source_{name}": value == SOURCE_HASHES[name] for name, value in history.items()}
    checks.update({f"same_{name}": value == history[name] for name, value in frozen.items()})
    checkpoint = Path(previous["source_checkpoint"])
    checkpoint_hash = digest(checkpoint)
    iteration = previous["source_iteration"]
    verify_trial_source(checkpoint, iteration, arm, checkpoint_hash)
    if iteration == 76600:
        rates = {2.25e-5}
    else:
        import torch
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        checks["checkpoint_payload_iteration"] = payload["iter"] == iteration
        rates = {float(group["lr"]) for group in payload["optimizer_state_dict"]["param_groups"]}
    checks.update(source_checkpoint_sha256=previous["source_checkpoint_sha256"] == checkpoint_hash,
                  continuing_from_next_update=previous["first_continuation_iteration"] == iteration + 1,
                  model_and_noise_restored=previous["actor_critic_and_noise_restored_exactly"] is True,
                  full_adam_state_restored=previous["adam_state_restored_exactly"] is True,
                  optimizer_lr_restored=len(rates) == 1 and math.isclose(previous["restored_learning_rate"], next(iter(rates)), rel_tol=1e-12),
                  run_arm=previous.get("reference_76600_sampling_trial") == arm,
                  runtime_sampler=(sampled["arm"] == arm and sampled["sampler"] ==
                                   ("UniformVelocityCommand" if arm == "control" else "BalancedCruiseCommand")))
    expected_agent = {
        "agent/max_iterations": (previous["target_global_iterations"], "experiment endpoint"),
        "agent/experiment_name": (f"w1196_v8_flat_stand_pose_{arm}_76600", "separate experiment label"),
        "agent/run_name": (f"from_flat_{checkpoint.stem}_seed42", "label of source checkpoint"),
        "agent/load_run": (checkpoint.parent.name, "actual source run"),
        "agent/load_checkpoint": (checkpoint.name, "actual source weights and optimizer"),
    }
    checks["runtime_num_envs"] = sampled["environments"] == previous["num_envs"] == expected_envs
    changes = []
    for section in ("env", "agent"):
        filename = f"params/{section}.yaml"
        old, new = (yaml.load((directory / filename).read_text(), Loader=ConfigLoader) for directory in (source, run))
        if section == "env":
            expected = BALANCED_SAMPLER if arm == "balanced" else BASE_SAMPLER
            checks["configured_sampler"] = new["commands"]["base_velocity"]["class_type"] == expected
        for entry in differences(old, new, section):
            key = entry["path"]
            value = entry.get("current", MISSING)
            reason = None
            if key in expected_agent and value == expected_agent[key][0]:
                reason = expected_agent[key][1]
            if key in ("env/scene/num_envs", "env/scene/terrain/num_envs") and value == expected_envs:
                reason = "requested parallel environment count for this machine"
            if key == "env/scene/robot/spawn/usd_path":
                relative = "/source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196/w1196/w1196.usd"
                old_path = entry.get("historical")
                if (isinstance(old_path, str) and isinstance(value, str) and old_path.endswith(relative)
                        and value.endswith(relative) and digest(Path(value)) ==
                        "9cfdc8afd4021a73bb1430642c72e6b7499bd8a68b964cf62c9b7958c073fa4e"):
                    reason = "equivalent project-relative W1196 USD and verified original artifact hash"
            if (arm == "balanced" and key == "env/commands/base_velocity/class_type"
                    and entry.get("historical") == BASE_SAMPLER and value == BALANCED_SAMPLER):
                reason = "sole experimental change: balanced replacement of 10% of moving draws"
            entry["allowed"] = reason is not None
            entry["reason"] = reason or "unexplained change from historical reference"
            changes.append(entry)
    return {"passed": all(checks.values()) and all(d["allowed"] for d in changes),
            "arm": arm, "source_run": str(source), "run": str(run), "historical_hashes": history,
            "pace_hashes": frozen, "checks": checks, "config_differences": changes,
            "restored_learning_rate": previous["restored_learning_rate"], "sampling_runtime": sampled}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--arm", choices=("control", "balanced"), required=True)
    parser.add_argument("--expected-envs", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.run.resolve(), args.source_run.resolve(), args.arm, args.expected_envs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output)
    print(json.dumps({"passed": result["passed"], "arm": args.arm, "differences": result["config_differences"]}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
