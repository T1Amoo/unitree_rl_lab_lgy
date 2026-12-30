"""Passive coverage of natural moving-to-zero transitions inside a V16 rollout."""

import torch


class HandoffCoverage:
    """Count every stop and sample its pre-response physical state for TensorBoard."""

    def __init__(self):
        self.total = None
        self.snapshot = {}

    @torch.no_grad()
    def update(self, env, previous_command, current_command):
        if self.total is None:
            self.total = torch.zeros((), device=env.device, dtype=torch.long)
            self.sums = torch.zeros(8, device=env.device, dtype=torch.float64)
            self.sensor = env.scene["contact_forces"]
            self.feet, names = self.sensor.find_bodies(["Link_L6", "Link_R6"], preserve_order=True)
            if names != ["Link_L6", "Link_R6"]:
                raise ValueError(f"V16 handoff contact bodies: {names}")

        stopped = previous_command.ne(0).any(dim=1) & current_command.eq(0).all(dim=1)
        stopped &= env.episode_length_buf > 1
        self.total += stopped.sum()

        # A lean sample of physical states avoids copying full 2048-environment histories.
        # A new zero command has not yet reached the physics step when this runs.
        if env.common_step_counter % 17 == 0:
            robot = env.scene["robot"].data
            contact = self.sensor.data.net_forces_w[:, self.feet, 2] > 5.0
            left, right = contact.unbind(dim=1)
            speed = robot.root_lin_vel_b[:, :2].norm(dim=1)
            joint_mse = (robot.joint_pos - robot.default_joint_pos).square().mean(dim=1)
            self.sums += torch.stack([
                stopped.sum(), (stopped * speed).sum(), (stopped & (speed >= 0.20)).sum(),
                (stopped & left & ~right).sum(), (stopped & right & ~left).sum(),
                (stopped & right & left).sum(), (stopped & ~left & ~right).sum(),
                (stopped * joint_mse).sum(),
            ])
            n, speed_sum, fast, left_only, right_only, both, neither, pose_mse = self.sums.unbind()
            denom = n.clamp_min(1.0)
            self.snapshot = {
                "V16_handoff/stop_count": self.total.float().clone(),
                "V16_handoff/sampled_stop_count": n.float(),
                "V16_handoff/speed_xy_m_s": (speed_sum / denom).float(),
                "V16_handoff/fraction_at_least_0p20_m_s": (fast / denom).float(),
                "V16_handoff/left_only_fraction": (left_only / denom).float(),
                "V16_handoff/right_only_fraction": (right_only / denom).float(),
                "V16_handoff/double_support_fraction": (both / denom).float(),
                "V16_handoff/no_contact_fraction": (neither / denom).float(),
                "V16_handoff/joint_offset_rms_rad": (pose_mse / denom).sqrt().float(),
            }
        logs = env.extras.get("log")
        if logs is not None:
            logs.update(self.snapshot)
