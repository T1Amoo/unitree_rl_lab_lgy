"""Isaac Lab 2.3.2 adapters. All terrain and contact information is training-only."""
from types import SimpleNamespace
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from . import math_utils as hm


def state(env):
    """One geometry/CoM update per control step; explicitly invalidated on reset."""
    cached = getattr(env, '_hs_cache', None)
    if cached is not None and cached.step == env.common_step_counter:
        return cached
    robot = env.scene['robot']; scan = env.scene['height_scanner']; sensor = env.scene['contact_forces']
    if not hasattr(env, '_hs_ids'):
        feet, _ = robot.find_bodies(['Link_R6', 'Link_L6'], preserve_order=True)
        contacts, _ = sensor.find_bodies(['Link_R6', 'Link_L6'], preserve_order=True)
        hips, _ = robot.find_joints(['joint_R1', 'joint_L1'], preserve_order=True)
        knees, _ = robot.find_joints(['joint_R4', 'joint_L4'], preserve_order=True)
        if not all(len(v) == 2 for v in (feet, contacts, hips, knees)):
            raise ValueError('W1196 foot/hip/knee mapping is incomplete')
        env._hs_ids = feet, contacts, hips, knees
    feet_ids, contact_ids, hips, knees = env._hs_ids
    root = robot.data.root_pos_w; heading = yaw_quat(robot.data.root_quat_w)
    hits = scan.data.ray_hits_w
    # Use actual ray coordinates: no assumption about raster ordering for PCA.
    q = heading[:, None].expand(-1, hits.shape[1], -1)
    points = quat_apply_inverse(q, hits-root[:, None])
    good = torch.isfinite(points).all(-1) & (points[..., 2].abs() < 3.)
    plane = hm.fit_plane(points, good)
    normal_w = quat_apply(heading, plane.normal)
    foot_q = robot.data.body_quat_w[:, feet_ids]
    local_z = torch.zeros(env.num_envs, 2, 3, device=env.device); local_z[..., 2] = 1
    normals = quat_apply(foot_q, local_z)
    # Center of the capsule sole, at its lowest plane; not the ankle joint origin.
    offset = torch.zeros_like(local_z); offset[..., 0] = .056; offset[..., 2] = -.0155
    feet = robot.data.body_pos_w[:, feet_ids] + quat_apply(foot_q, offset)
    forces = sensor.data.net_forces_w[:, contact_ids]
    magnitude = forces.norm(dim=-1)
    anchor = (feet * (magnitude+1e-6)[..., None]).sum(1) / (magnitude.sum(1)+2e-6)[:, None]
    if not hasattr(env, '_hs_masses'):
        env._hs_masses = robot.root_physx_view.get_masses().to(env.device)
    mass = env._hs_masses
    com = (robot.data.body_com_pos_w * mass[..., None]).sum(1) / mass.sum(1)[:, None]
    com_vel = (robot.data.body_com_vel_w[..., :3] * mass[..., None]).sum(1) / mass.sum(1)[:, None]
    if not hasattr(env, '_hs_prev_vel'):
        env._hs_prev_vel = com_vel.clone()
        env._hs_acc = torch.zeros_like(com_vel)
        env._hs_age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env._hs_requested = torch.zeros(env.num_envs, device=env.device)
        env._hs_progress = torch.zeros_like(env._hs_requested)
        env._hs_traverse = torch.zeros_like(env._hs_requested)
        env._hs_last_step = env.common_step_counter-1
    # Reset rows have no valid derivative history. Other rows are not advanced
    # twice when observations are recomputed after a partial reset in this step.
    fresh_step = env._hs_last_step != env.common_step_counter
    if fresh_step:
        acceleration = (com_vel-env._hs_prev_vel)/env.step_dt
        env._hs_acc = torch.where((env._hs_age>0)[:, None],
                                 .2*acceleration+.8*env._hs_acc, 0.)
        env._hs_prev_vel.copy_(com_vel); env._hs_age += 1
        env._hs_last_step = env.common_step_counter
    cmd = env.command_manager.get_command('base_velocity')
    grade, moving = hm.motion_grade(plane.normal, cmd)
    v_heading = quat_apply_inverse(heading, robot.data.root_lin_vel_w)
    speed = cmd[:, :2].norm(dim=-1)
    progress_speed = (v_heading[:, :2]*cmd[:, :2]).sum(-1) / speed.clamp_min(.08)
    progress_ratio = (progress_speed/speed.clamp_min(.08)).clamp(0, 1)
    if fresh_step:
        env._hs_requested += speed * moving * env.step_dt
        env._hs_progress += progress_speed * moving * env.step_dt
        local_x = (root-env.scene.env_origins)[:, 0].abs()
        env._hs_traverse = torch.maximum(env._hs_traverse, local_x)
    result = SimpleNamespace(step=env.common_step_counter, robot=robot, plane=plane,
        heading=heading, normal_w=normal_w, feet=feet, normals=normals, forces=forces,
        magnitude=magnitude, anchor=anchor, com=com, com_vel=com_vel,
        acceleration=env._hs_acc, command=cmd, grade=grade, moving=moving,
        progress=progress_ratio, hip_ids=hips, knee_ids=knees, points=points)
    env._hs_cache = result
    return result


def height_scan49(env):
    s = state(env)
    # Root-relative heights with the V8 root-height offset; raster kept y-major.
    return hm.compress_scan(-s.points[..., 2] - .51722)


def pca5(env):
    return state(env).plane.descriptor()


def zmp_reward(env):
    s = state(env)
    reward, distance, valid, _ = hm.slope_zmp(s.com, s.acceleration, s.feet, s.normals, s.forces)
    valid &= env._hs_age >= 2
    env.extras['log']['HumoSlope/zmp_valid_fraction'] = valid.float().mean()
    env.extras['log']['HumoSlope/zmp_distance'] = distance[valid].mean() if valid.any() else 0.
    return torch.where(valid, reward, 0.)


def com_reward(env):
    s = state(env)
    # Geometric height is heading-slope conditioned even during zero commands;
    # ascent/descent offsets follow commanded translation when it is nonzero.
    grade = torch.where(s.moving, s.grade, s.plane.slope)
    target = hm.com_target(grade, nominal=env.cfg.humoslope_nominal_com_height)
    height = s.com[:, 2]-s.anchor[:, 2]
    valid = s.plane.valid & (s.magnitude.sum(-1)>5)
    env.extras['log']['HumoSlope/com_height'] = height.mean()
    env.extras['log']['HumoSlope/com_target'] = target.mean()
    return torch.exp(-((height-target)/.025).square()) * valid


def biomechanics_reward(env):
    s = state(env); r = s.robot
    torque = r.data.applied_torque; vel = r.data.joint_vel
    hip = torque[:, s.hip_ids]*vel[:, s.hip_ids]
    knee = torque[:, s.knee_ids]*vel[:, s.knee_ids]
    delta = quat_apply_inverse(s.heading, s.feet[:, 0]-s.feet[:, 1])
    return hm.power_prior(hip, knee, s.grade, s.moving & s.plane.valid,
                          s.progress, delta[:, 0])


def swing_reward(env):
    s = state(env)
    swing = (s.magnitude<5) & (s.magnitude.flip(-1)>=5)
    # W1196 forward hip flexion is negative joint-1 rotation. Calibrate in this
    # flexion-positive convention. Forward-dominant only; reverse/sideways use PPO.
    active = s.moving & s.plane.valid & (s.command[:, 0]>.08)
    active &= s.command[:, 0] > 2*s.command[:, 1].abs()
    return hm.swing_prior(-s.robot.data.joint_pos[:, s.hip_ids], s.grade, swing,
        active, s.progress, env.cfg.humoslope_swing_beta0, env.cfg.humoslope_swing_beta1)


def slope_feet_alignment(env):
    s = state(env)
    error = 1-(s.normals*s.normal_w[:, None]).sum(-1).clamp(-1, 1).square()
    return (error*(s.magnitude>5)).sum(-1)*s.plane.valid


def normal_velocity_l2(env):
    s = state(env)
    return (s.robot.data.root_lin_vel_w*s.normal_w).sum(-1).square()


def tile_exit(env):
    """Truncate before discontinuous neighboring tile seams; not a fall penalty."""
    xy=(env.scene['robot'].data.root_pos_w-env.scene.env_origins)[:, :2].abs()
    return (xy[:,0]>5.75) | (xy[:,1]>2.75)


def terrain_curriculum(env, env_ids):
    """Promote sustained moving episodes with progress across the flat/ramp boundary."""
    terrain = env.scene.terrain
    if hasattr(env, '_hs_requested'):
        request = env._hs_requested[env_ids]
        ratio = env._hs_progress[env_ids]/request.clamp_min(.1)
        enough = request > 1.
        # Do not promote a fallen episode, or promote by standing on a flat tile.
        survived = env.termination_manager.time_outs[env_ids]
        up = enough & survived & (ratio>.7) & (env._hs_traverse[env_ids]>2.75)
        down = enough & ((ratio<.35) | ~survived)
        # Clamp at the hardest row; stock importer randomly redistributes overflow.
        up &= terrain.terrain_levels[env_ids] < terrain.max_terrain_level-1
        terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()
