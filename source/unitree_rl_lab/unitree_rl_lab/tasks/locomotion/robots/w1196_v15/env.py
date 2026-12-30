"""Seed real moving handoff histories on sampled resets, preserving all other environments."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..w1196_v6.env import W1196V6Env
from ..w1196_v14.disturbances import recovery_end


# Frames in the bank use the same actuation/observation order as the Isaac actor.
TERMS = {'base_ang_vel': (0, 3), 'projected_gravity': (3, 6), 'velocity_commands': (6, 9),
         'joint_pos_rel': (9, 21), 'joint_vel_rel': (21, 33), 'last_action': (33, 45), 'gait_phase': (45, 47)}


def seed_history(ring, ids, history):
    """Partial-row restoration: the Isaac buffer's next append advances its common head once."""
    length = history.shape[1]
    assert length == ring.max_length
    if ring._buffer is None:
        ring._buffer = torch.zeros(length, ring.batch_size, history.shape[-1], device=ids.device)
    order = (ring._pointer + 1 + torch.arange(length, device=ids.device)) % length
    ring._buffer[order[:, None], ids[None, :]] = history.transpose(0, 1)
    ring._num_pushes[ids] = length


class W1196V15Env(W1196V6Env):
    def load_bank(self):
        path = Path(self.cfg.handoff_bank)
        meta = json.loads(path.with_suffix('.json').read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta['bank_sha256'] or self.cfg.pace_parameters_sha256 != meta['paired_pace_sha256']:
            raise ValueError('V15 handoff bank and paired actuator provenance differ')
        if meta['checkpoint_sha256'] != 'aa11970fd9021cfa61475ddcbb52eb48b1bc55ec6103e7c68dcae6fb9ca16325':
            raise ValueError('Expected flat walking policy 75000 for the stationary-expert handoff bank')
        with np.load(path, allow_pickle=False) as bank:
            sdk = bank['joint_names'].tolist()
            isaac = self.scene['robot'].joint_names
            assert isaac == [f'joint_{side}{i}' for i in range(1, 7) for side in 'RL']
            order = [sdk.index(name) for name in isaac]
            self.bank = {key: torch.as_tensor(bank[key], device=self.device).float()
                         for key in ('joint_pos', 'joint_vel', 'last_action', 'obs_history', 'root_state')}
            for key in ('joint_pos', 'joint_vel', 'last_action'):
                self.bank[key] = self.bank[key][:, order]
        assert self.bank['obs_history'].shape == (meta['samples'], 15, 47)
        self.handoffs = torch.zeros((), dtype=torch.long, device=self.device)
        self.reset_count = torch.zeros_like(self.handoffs)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not hasattr(self, 'bank'):
            self.load_bank()
        self.reset_count += len(env_ids)
        ids = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.handoff_fraction]
        if not len(ids):
            return
        self.handoffs += len(ids)
        select = torch.randint(len(self.bank['root_state']), (len(ids),), device=self.device)
        root = self.bank['root_state'][select].clone()
        root[:, :3] += self.scene.env_origins[ids]
        robot = self.scene['robot']
        robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
        robot.write_root_velocity_to_sim(root[:, 7:], env_ids=ids)
        robot.write_joint_state_to_sim(self.bank['joint_pos'][select], self.bank['joint_vel'][select], env_ids=ids)
        history = self.bank['obs_history'][select]
        last = self.bank['last_action'][select]
        self.action_manager.action[ids] = last
        self.action_manager.prev_action[ids] = history[:, -1, 33:45]
        bias = self._joint_zero_bias[ids]
        q0 = robot.data.default_joint_pos[ids]
        applied = torch.cat((history[:, :, 33:45], last[:, None]), dim=1)
        targets = q0[:, None] + .25 * applied - bias[:, None]
        robot.set_joint_position_target(targets[:, -1], env_ids=ids)
        for name, actuator in robot.actuators.items():
            ring = actuator.delay_buffers['position']._circular_buffer
            j = robot.joint_names.index('joint_' + name)
            length = ring.max_length
            ticks = (length + self.cfg.decimation - 1) // self.cfg.decimation
            commands = targets[:, -ticks:, j:j+1].repeat_interleave(self.cfg.decimation, dim=1)
            seed_history(ring, ids, commands[:, -length:])
        # Warm-start sensor history for a continuously shadowed stationary expert. All
        # historical command/phase channels are zero. Privileged-only terms start at reset.
        buffers = self.observation_manager._group_obs_term_history_buffer
        for term, (lo, hi) in TERMS.items():
            values = history[:, :, lo:hi]
            seed_history(buffers['critic'][term], ids, values)
            if term == 'joint_pos_rel':
                values = values + bias[:, None]
            noise_limit = {'base_ang_vel': .04, 'projected_gravity': .05,
                           'joint_pos_rel': .01, 'joint_vel_rel': .075}.get(term, 0.)
            if noise_limit and self.cfg.observations.policy.enable_corruption:
                values = values + torch.empty_like(values).uniform_(-noise_limit, noise_limit)
            seed_history(buffers['policy'][term], ids, values)
        recovery_end(self)[ids] = round(.85 / self.step_dt)
