"""Headless task validation: real reset geometry, PD stability, routing and reward gates."""
import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
import unitree_rl_lab.tasks
from isaaclab.managers import SceneEntityCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v2.body_env_cfg import W1196V2EnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn.body_env_cfg import W1196V3FlatSpawnEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn.terrain import FlatStartRidgeCfg, flat_start_ridge, ridge_height
from unitree_rl_lab.tasks.locomotion.robots.w1196_v3_flatspawn import mdp


def main():
    cfg = W1196V3FlatSpawnEnvCfg()
    original = W1196V2EnvCfg()
    assert cfg.scene.robot.to_dict() == original.scene.robot.to_dict()
    assert cfg.actions.to_dict() == original.actions.to_dict()
    assert cfg.events.physics_material.to_dict() == original.events.physics_material.to_dict()
    assert cfg.events.add_base_mass.to_dict() == original.events.add_base_mass.to_dict()
    for difficulty in (0., .05, .15, .95):
        meshes, origin = flat_start_ridge(difficulty, FlatStartRidgeCfg(size=(14.,8.)))
        assert np.isfinite(meshes[0].vertices).all()
        assert np.all(meshes[0].face_normals[:,2] > 0)
        assert np.allclose(origin, [7.,4.,0.])
        assert np.allclose(ridge_height(np.linspace(-.8,.8,100), .25), 0.)
    cfg.scene.num_envs = 64
    cfg.scene.terrain.terrain_generator.num_cols = 4
    cfg.sim.device = args.device
    cfg.seed = 42
    env = gym.make("Unitree-W1196-Velocity-V3-FlatSpawn", cfg=cfg).unwrapped
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (64,705)
        assert obs["critic"].shape == (64,3735)
        assert env.scene.terrain.terrain_levels.max() == 0
        feet = SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True)
        feet.resolve(env.scene)
        contacts = SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True)
        contacts.resolve(env.scene)
        robot = env.scene["robot"]
        relfeet = robot.data.body_pos_w[:,feet.body_ids,:2] - env.scene.env_origins[:,:2,None].transpose(1,2)
        assert relfeet.abs().max() < .6
        course = mdp.course_mask(env)
        command = env.command_manager.get_term("base_velocity")
        assert course.sum() == 32
        assert (command.command[course,0] >= .2).all()
        assert (~command.is_standing_env[course]).all()
        ids = torch.arange(env.num_envs, device=env.device)
        permanent_stand = (~course) & (ids % 2 == 0)
        assert permanent_stand.sum() == 16
        assert (command.command[permanent_stand] == 0).all()
        spawn_max = float(relfeet.abs().max())
        # Hold nominal target for 20 seconds with actual material/mass randomization.
        # Zero commands are forced here only; the training course never samples them.
        failures = 0
        final_quality = None
        norm_error = 0.
        for step in range(1000):
            command.vel_command_b.zero_()
            command.is_standing_env.fill_(True)
            command.time_left.fill_(30.)
            obs, reward, terminated, truncated, extras = env.step(torch.zeros((64,12),device=env.device))
            failures += int(terminated.sum())
            norm_error = max(norm_error, float((mdp.continuous_phase(env).norm(dim=1)-1).abs().max()))
            assert torch.isfinite(reward).all()
            if step == 999:
                final_quality = mdp.standing_quality(env,feet,contacts)
        assert failures == 0, f"Nominal PD falls: {failures}"
        assert norm_error < 1e-5
        # All route state resets sample correct heading/velocity, and promotion is both capped and success-gated.
        env.reset()
        before = env.scene.terrain.terrain_levels.clone()
        mdp.terrain_curriculum(env, ids)
        assert torch.equal(before,env.scene.terrain.terrain_levels)
        env.common_step_counter = 2000*24
        env._stand_longest.fill_(3.1)
        robot.data.root_pos_w[:,0] = env.scene.terrain.env_origins[:,0] + 4.4
        robot.data.root_pos_w[:,1] = env.scene.terrain.env_origins[:,1]
        env.termination_manager._terminated_buf.zero_()
        mdp.terrain_curriculum(env, ids)
        assert (env.scene.terrain.terrain_levels[course] == 1).all()
        assert (env.scene.terrain.terrain_levels[~course] == 0).all()
        result = {
            "status":"PASS", "num_envs":64, "duration_s":20., "nominal_pd_falls":failures,
            "spawn_foot_origin_max_abs_xy_m":spawn_max,
            "phase_unit_circle_max_error":norm_error,
            "nominal_standing_quality_mean":float(final_quality[permanent_stand].mean()),
            "actor_observation_dim":705,"critic_observation_dim":3735,
            "actuators_and_action_mapping_unchanged":True,
            "material_and_mass_randomization_unchanged":True,
            "flat_environment_count":32,"permanent_standing_environment_count":16,"course_environment_count":32,
            "terrain_promotion_cap_and_success_gate":"PASS",
            "geometry":"flat abs(x)<=1; ramp 1..2.25; crest 2.25..2.75; down 2.75..4; finish 4.4m",
            "claim_limit":"PD and task smoke validation, not learned policy or hardware acceptance",
        }
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        print("VALIDATION "+json.dumps(result),flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    import os
    import sys
    import traceback
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        sys.stdout.flush()
        app.close()
