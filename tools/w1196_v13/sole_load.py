"""Ground-normal load sharing across a W1196 sole on the V13 flat terrain."""
import torch
import warp as wp
from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.sensors import ContactSensorCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v10.running_math import duty_from_command

SIDES = ('R', 'L')
WEIGHT = .55


@wp.kernel
def _sum_half_loads(force: wp.array(dtype=float), point: wp.array(dtype=wp.vec3),
                    normal: wp.array(dtype=wp.vec3), count: wp.array(dtype=wp.int32),
                    start: wp.array(dtype=wp.int32), position: wp.array(dtype=wp.vec3),
                    orientation: wp.array(dtype=wp.vec4), channels: wp.array2d(dtype=float)):
    i = wp.tid()
    q = orientation[i]  # Isaac articulation link quaternion, wxyz
    rotation = wp.quat(q[1], q[2], q[3], q[0])
    total = float(0.)
    left = float(0.)
    right = float(0.)
    front = float(0.)
    rear = float(0.)
    for j in range(start[i], start[i] + count[i]):
        fz = wp.abs(force[j] * normal[j][2])
        local = wp.quat_rotate_inv(rotation, point[j] - position[i])
        total += fz
        # Exclude a narrow centre line so contacts near the dividing line
        # cannot by themselves satisfy both sides. Longitudinal midpoint
        # matches the MuJoCo acceptance test in the ankle link frame.
        if local[1] > .002:
            left += fz
        if local[1] < -.002:
            right += fz
        if local[0] > .0595:
            front += fz
        if local[0] < .0535:
            rear += fz
    channels[i, 0] = total
    channels[i, 1] = left
    channels[i, 2] = right
    channels[i, 3] = front
    channels[i, 4] = rear


def score(loads, elapsed, previous_stance, planned, weight_n, cmd):
    total, left, right, fore, aft = loads.unbind(-1)
    target = (.05 * total).clamp_min(1.)
    width = (torch.minimum(left, right) / target).clamp(0., 1.)
    length = (torch.minimum(fore, aft) / target).clamp(0., 1.)
    # Prior measured stance is causal. Bound it to avoid rewarding lingering
    # on the ground, and fall back to the planned duration at first contact.
    estimated = torch.where(previous_stance > .04, previous_stance, planned)
    phase = elapsed / estimated.clamp(min=.90 * planned, max=1.40 * planned)
    window = ((phase - .25) / .10).clamp(0., 1.) * ((.75 - phase) / .10).clamp(0., 1.)
    forward = (cmd[:, 0] >= .10) & (cmd[:, 1].abs() < .05) & (cmd[:, 2].abs() < .10)
    loaded = total >= .20 * weight_n[:, None]
    # A small longitudinal contribution only when both transverse halves
    # carry load. Simultaneous loading of two feet earns no extra bonus.
    quality = .75 * width + .25 * torch.minimum(width, length)
    return forward * (quality * loaded * window).amax(dim=1)


class HalfSoleLoad(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.views = [env.scene.sensors['sole_ground_' + side].contact_physx_view for side in SIDES]
        for view in self.views:
            if view.sensor_count != env.num_envs or view.filter_count != 1:
                raise ValueError(f'Unexpected foot/ground contact view: {view.sensor_count} x {view.filter_count}')
        self.foot_ids, _ = env.scene['robot'].find_bodies(['Link_' + s + '6' for s in SIDES], preserve_order=True)
        self.buffers = [torch.zeros(env.num_envs, 5, device=env.device) for _ in SIDES]

    def read(self, env):
        data = env.scene['robot'].data
        stream = wp.stream_from_torch(torch.cuda.current_stream(env.device))
        for foot, view, buf in zip(self.foot_ids, self.views, self.buffers):
            force, points, normals, _, counts, starts = view.get_contact_data(env.physics_dt)
            inputs = [wp.from_torch(force.flatten()), wp.from_torch(points, dtype=wp.vec3),
                      wp.from_torch(normals, dtype=wp.vec3), wp.from_torch(counts.flatten().view(torch.int32)),
                      wp.from_torch(starts.flatten().view(torch.int32)),
                      wp.from_torch(data.body_link_pos_w[:, foot].contiguous(), dtype=wp.vec3),
                      wp.from_torch(data.body_link_quat_w[:, foot].contiguous(), dtype=wp.vec4),
                      wp.from_torch(buf)]
            wp.launch(_sum_half_loads, dim=env.num_envs, inputs=inputs, stream=stream, device=str(env.device))
        return torch.stack(self.buffers, dim=1)

    def __call__(self, env, sensor_cfg):
        term = env.command_manager.get_term('base_velocity')
        contact = env.scene.sensors[sensor_cfg.name].data
        ids = sensor_cfg.body_ids
        return score(self.read(env), contact.current_contact_time[:, ids], contact.last_contact_time[:, ids],
                     env.cfg.gait.period * duty_from_command(term.command), term.weight_N, term.command)


def configure(cfg, contract):
    terrain = cfg.scene.terrain
    assert terrain.terrain_type == 'generator' and set(terrain.terrain_generator.sub_terrains) == {'flat'}
    ground = terrain.prim_path + '/terrain/mesh'
    for side in SIDES:
        setattr(cfg.scene, 'sole_ground_' + side, ContactSensorCfg(
            prim_path='{ENV_REGEX_NS}/Robot/base/Link_' + side + '6',
            filter_prim_paths_expr=[ground], max_contact_data_count_per_prim=48))
    cfg.rewards.midstance_sole_load = RewardTermCfg(
        func=HalfSoleLoad, weight=WEIGHT, params={'sensor_cfg': cfg.rewards.support_transfer.params['sensor_cfg']})
    contract.update(variant='flat_running_fixed050_midstance_sole_load', midstance_sole_load=dict(
        weight=WEIGHT, ground_filter=ground, share_per_half=.05, min_half_load_N=1.,
        min_foot_weight_fraction=.20, lateral_center_exclusion_m=.002, fore_aft_midpoint_m=.0565,
        fore_aft_center_exclusion_m=.003, phase_window=[.25,.75], phase_ramp=.10,
        duration='last completed stance bounded to 0.90-1.40 times planned; planned at first touchdown',
        straight_forward=[.10,.05,.10], aggregation='max over feet, .75 width + .25 min(width, length)'))


@torch.no_grad()
def verify(env):
    cfg = env.reward_manager.get_term_cfg('midstance_sole_load')
    term = cfg.func
    actions = torch.zeros_like(env.action_manager.action)
    loaded = torch.zeros(2, dtype=torch.long, device=env.device)
    balanced = torch.zeros_like(loaded)
    sum_abs = torch.zeros(2, device=env.device)
    sum_ref = torch.zeros_like(sum_abs)
    peak_buffer = [0, 0]
    try:
        for _ in range(24):
            env.step(actions)
            loads = term.read(env)
            assert torch.isfinite(loads).all() and (loads >= 0.).all()
            for i, view in enumerate(term.views):
                ref = view.get_contact_force_matrix(env.physics_dt)[:, 0, 2].abs()
                counts = view.get_contact_data(env.physics_dt)[4].long()
                peak_buffer[i] = max(peak_buffer[i], int(counts.sum()))
                sum_abs[i] += (loads[:, i, 0] - ref).abs().sum()
                sum_ref[i] += ref.sum()
                loaded[i] += (ref > 10.).sum()
                balanced[i] += ((loads[:, i, 1:3].amin(-1) > 1.) & (ref > 10.)).sum()
        error = sum_abs / sum_ref.clamp_min(1.)
        assert (loaded > 0).all() and (balanced > 0).all(), (loaded, balanced, peak_buffer)
        assert (error < .01).all(), (error, sum_ref, sum_abs)
        assert all(n < v.max_contact_data_count for n, v in zip(peak_buffer, term.views))
        # The partition must refer to the correct environment, not just have the right total force.
        robot = env.scene['robot']
        for i, side in enumerate(SIDES):
            paths = env.scene.sensors['sole_ground_' + side].body_physx_view.prim_paths
            expected = [p+'/Robot/base/Link_'+side+'6' for p in env.scene.env_prim_paths]
            assert list(paths) == expected, (paths[:3], expected[:3])
            assert robot.body_names[term.foot_ids[i]] == 'Link_'+side+'6'
        cmd = actions.new_zeros(7, 3)
        cmd[:, 0] = .6
        cmd[1, 0] = 0.
        cmd[2, 2] = .4
        sample = actions.new_tensor([50., 25., 25., 25., 25.]).expand(7, 2, 5).clone()
        sample[3, :, 1] = 0.
        sample[4] = 0.
        elapsed = actions.new_full((7, 2), .12)
        elapsed[5] = .02
        elapsed[6] = .24
        result = score(sample, elapsed, torch.full_like(elapsed, .26), torch.full_like(elapsed, .2),
                       actions.new_full((7,), 100.), cmd)
        torch.testing.assert_close(result, actions.new_tensor([1., 0., 0., 0., 0., 0., 0.]))
        return dict(foot_order=list(SIDES), tested_steps=24, loaded_samples=loaded.tolist(),
                    samples_with_both_transverse_halves=balanced.tolist(), relative_total_force_error=error.tolist(),
                    peak_contact_points=peak_buffer, buffer_capacity=[v.max_contact_data_count for v in term.views],
                    name_and_env_order_verified=True, eligibility_and_bounded_score_verified=True)
    finally:
        env.reset()
