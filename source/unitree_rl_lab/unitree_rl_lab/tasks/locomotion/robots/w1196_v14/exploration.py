"""W1196 V14's per-joint Gaussian exploration limits in normalized action units."""
import torch


STD_BOUNDS = (0.05, 0.8)


def bound_exploration(algorithm, bounds):
    """Project the existing RSL-RL parameter before sampling and after each Adam step."""
    std = algorithm.policy.std
    low, high = bounds
    if not 0 < low < high or not isinstance(std, torch.nn.Parameter) or std.shape != (12,):
        raise ValueError("V14 requires a trainable scalar standard deviation per joint")

    @torch.no_grad()
    def project(optimizer, args, kwargs):
        torch._assert_async(torch.isfinite(std).all(), "Nonfinite V14 exploration standard deviation")
        std.clamp_(low, high)

    project(algorithm.optimizer, (), {})
    algorithm.optimizer.register_step_post_hook(project)
