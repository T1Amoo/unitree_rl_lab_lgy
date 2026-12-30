"""Restore a V2 checkpoint without resetting its Adam state or adaptive learning rate."""

import hashlib
from pathlib import Path
import torch


def restore(runner, checkpoint, expected_iteration):
    checkpoint = Path(checkpoint).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(payload["iter"]) != expected_iteration:
        raise ValueError(f"Expected iteration {expected_iteration}, got {payload['iter']}")
    for name, value in payload["model_state_dict"].items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {name}")
    runner.load(str(checkpoint), load_optimizer=True, map_location=runner.device)
    for name, value in runner.alg.policy.state_dict().items():
        torch.testing.assert_close(value.cpu(), payload["model_state_dict"][name], rtol=0, atol=0)
    actual = runner.alg.optimizer.state_dict()
    expected = payload["optimizer_state_dict"]
    if actual["param_groups"] != expected["param_groups"] or actual["state"].keys() != expected["state"].keys():
        raise AssertionError("Optimizer state was not restored")
    for index, state in expected["state"].items():
        for key, value in state.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(actual["state"][index][key].cpu(), value.cpu(), rtol=0, atol=0)
            elif actual["state"][index][key] != value:
                raise AssertionError((index, key))
    rates = {float(group["lr"]) for group in actual["param_groups"]}
    if len(rates) != 1 or not expected["state"]:
        raise ValueError("Expected initialized PPO Adam with a shared learning rate")
    # RSL-RL 3.1.2 load() restores Adam's lr but not PPO.learning_rate.
    # Restore both so the first KL adaptation does not jump back to the config's 1e-3.
    runner.alg.learning_rate = rates.pop()
    if runner.current_learning_iteration != expected_iteration:
        raise AssertionError("Runner iteration was not restored")
    # A saved model_N already contains update N; continue at N+1.
    runner.current_learning_iteration = expected_iteration + 1
    return {
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "source_iteration": expected_iteration,
        "first_finetune_iteration": runner.current_learning_iteration,
        "actor_critic_and_noise_restored_exactly": True,
        "adam_state_restored_exactly": True,
        "restored_learning_rate": runner.alg.learning_rate,
    }
