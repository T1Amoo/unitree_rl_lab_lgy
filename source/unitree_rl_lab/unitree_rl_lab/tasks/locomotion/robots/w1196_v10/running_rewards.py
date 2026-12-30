"""Running reward composition; adapted from Siekmann et al. (2011.01387).

Uses smooth periodic force/velocity costs, not reference joint trajectories.
The phase sigmoid is a deterministic approximation, not the paper's Von Mises CDF.
"""
import torch
from .running_math import periodic_score, stance_weight, duty_from_command, foot_width_cost, foot_gap_cost
from .rewards import phases, command, velocity_yaw_frame, foot_geometry


def gait(env, sensor_cfg, asset_cfg):
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:,sensor_cfg.body_ids].norm(dim=-1)
    speed = env.scene[asset_cfg.name].data.body_lin_vel_w[:,asset_cfg.body_ids].norm(dim=-1)
    return periodic_score(phases(env), duty_from_command(command(env)), force, speed)


def contact_schedule(env, sensor_cfg):
    contact = (env.scene.sensors[sensor_cfg.name].data.net_forces_w[:,sensor_cfg.body_ids].norm(dim=-1)>5.).float()
    stance = stance_weight(phases(env),duty_from_command(command(env)))
    return (stance*contact+(1.-stance)*(1.-contact)).mean(-1)


def clearance(env, asset_cfg):
    phase=phases(env);duty=duty_from_command(command(env))
    swing=((phase-duty)/(1.-duty)).clamp(0.,1.)
    desired=.05*torch.sin(torch.pi*swing).square()
    height=env.scene[asset_cfg.name].data.body_pos_w[:,asset_cfg.body_ids,2]-env.scene.env_origins[:,None,2]-.015
    return torch.exp(-((height-desired)/.035).square()).mean(-1)


def orientation(env):
    g=env.scene['robot'].data.projected_gravity_b
    # Allow pitch for forward acceleration; still constrain side lean.
    return g[:,1].square()+.25*g[:,0].square()


def height(env):
    h=env.scene['robot'].data.root_link_pos_w[:,2]-env.scene.env_origins[:,2]
    # Broad soft band permits the vertical motion required for running.
    return (torch.relu(.43-h)+torch.relu(h-.56)).square()


def foot_gap(env, asset_cfg):
    _,gap,_=foot_geometry(env,asset_cfg)
    return foot_gap_cost(gap)


def foot_width(env, asset_cfg):
    # Signed L-minus-R width in the horizontal heading frame. Never command-gated.
    return foot_width_cost(foot_geometry(env,asset_cfg)[2])


def foot_heading(env, asset_cfg):
    yaw,_,_=foot_geometry(env,asset_cfg)
    return torch.relu(yaw.abs()-.25).square().mean(-1)


def flight_fraction(env, sensor_cfg):
    force=env.scene.sensors[sensor_cfg.name].data.net_forces_w[:,sensor_cfg.body_ids].norm(dim=-1)
    return (force<5.).all(-1).float()
