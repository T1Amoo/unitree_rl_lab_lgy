"""W1196 MuJoCo replay using the shared policy runtime.

Native implicitfast PD approximates the unchanged Isaac implicit drives.
The PhysX joint speed caps are monitored, not emulated by editing qvel.
V5 uses explicit PD plus the official PACE DC torque-speed envelope each physics step.
The colleague profile uses explicit DC for joints 1..5 and explicit ideal PD for 6.
Its default delay is the integer midpoint of each group's training range.
"""
import argparse
import csv
import json
from pathlib import Path
import queue
import sys
import time

import mujoco
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196'
sys.path.insert(0, str(ROOT / 'deploy/rl_real_py'))
from rl_real_py.policy_runtime import Policy
from terrain import add_terrain, _check_terrain, RAMP_START, RAMP_RUN, RAMP_HEIGHT, RAMP_WIDTH, PLATFORM_LENGTH
from command_delay import JointCommandDelay
from dc_motor import dc_effort


class Replay:
    def __init__(self, run_dir, xml=ASSET/'w1196_scene.xml', terrain='flat', command=(0., 0., 0.)):
        self.run_dir = Path(run_dir).resolve()
        dep = yaml.safe_load((self.run_dir / 'params/deploy.yaml').read_text())
        self.policy = Policy({'publish_rate': 1/dep['physics_dt'], 'inference_backend': 'torch',
                              'joint_index_in_real': [n.removeprefix('joint_') for n in dep['joint_names']]},
                             self.run_dir, ROOT)
        self.command_delay = JointCommandDelay([dep.get('command_delay_steps', {}).get(n, 0) for n in dep['joint_names']])
        self.dep, self.terrain = dep, terrain
        self.colleague_motor = dep.get('actuator_profile') == 'colleague_nominal_dc_delay_v1'
        self.dc_motor = dep.get('pace_model') == 'official_pace_dc_v0.2.0' or self.colleague_motor
        self.dc_mask = np.zeros(12, dtype=bool)
        if self.colleague_motor:
            delays = np.zeros(12, dtype=np.int64)
            for group in dep['actuators'].values():
                delays[group['joint_ids']] = sum(group['delay']) // 2
            self.command_delay = JointCommandDelay(delays)
        self.command = self.policy.cmd
        command = np.asarray(command, dtype=np.float32)
        if not np.isfinite(command).all() or np.any(command < self.policy.cmd_min) or np.any(command > self.policy.cmd_max):
            raise ValueError('Command outside the selected policy deployment ranges')
        self.command[:] = command
        spec = mujoco.MjSpec.from_file(str(xml))
        if terrain == 'ramp':
            add_terrain(spec)
        self.model = spec.compile()
        self.model.opt.timestep = dep['physics_dt']
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body('base').id
        free = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1:
            raise ValueError('Expected exactly one floating base')
        self.base_qpos = self.model.jnt_qposadr[free[0]]
        ids = [self.model.joint(n).id for n in dep['joint_names']]
        self.qpos = self.model.jnt_qposadr[ids]
        self.dofs = self.model.jnt_dofadr[ids]
        self.motors = np.array([np.flatnonzero(self.model.actuator_trnid[:, 0] == i).item() for i in ids])
        self.kp, self.kd = np.asarray(dep['stiffness']), np.asarray(dep['damping'])
        self.effort, self.speed = np.zeros(12), np.zeros(12)
        self.saturation = np.zeros(12)
        for group in dep['actuators'].values():
            self.effort[group['joint_ids']] = group['effort_limit_sim']
            self.speed[group['joint_ids']] = group['velocity_limit_sim']
            if self.dc_motor and group['torque_model'] == 'dc_motor':
                self.saturation[group['joint_ids']] = group['saturation_effort']
                self.dc_mask[group['joint_ids']] = True
        self.model.dof_armature[self.dofs] = dep['armature']
        self.model.dof_frictionloss[self.dofs] = dep['friction']
        self.model.dof_damping[self.dofs] = dep['viscous_friction']
        self.model.actuator_gaintype[self.motors] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_biastype[self.motors] = mujoco.mjtBias.mjBIAS_AFFINE
        self.model.actuator_gainprm[self.motors] = 0.
        self.model.actuator_biasprm[self.motors] = 0.
        self.model.actuator_gainprm[self.motors, 0] = self.kp
        self.model.actuator_biasprm[self.motors, 1] = -self.kp
        self.model.actuator_biasprm[self.motors, 2] = -self.kd
        if self.dc_motor:
            # Torque inputs: no native PD gains/biases remain in the MuJoCo motor.
            self.model.actuator_gainprm[self.motors, 0] = 1.
            self.model.actuator_biasprm[self.motors] = 0.
        self.model.actuator_ctrllimited[self.motors] = False
        self.model.actuator_forcelimited[self.motors] = True
        self.model.actuator_forcerange[self.motors] = np.column_stack((-self.effort, self.effort))
        self.feet = [self.model.body(n).id for n in ('Link_R6','Link_L6')]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        i = self.base_qpos
        self.data.qpos[i:i+3] = self.dep['base_init_state']['pos']
        self.data.qpos[i+3:i+7] = self.dep['base_init_state']['rot']
        self.data.qpos[self.qpos] = self.policy.default_real
        self.target = self.policy.default_real.copy()
        # Isaac's reset-forward write seeds each delay queue with the reset pose.
        self.command_delay.reset(self.target)
        self.data.ctrl[self.motors] = 0. if self.dc_motor else self.target
        self.policy.reset()
        self.fallen = False
        self.rows = []
        self.physics_steps = self.speed_exceedances = self.torque_saturations = 0
        mujoco.mj_forward(self.model, self.data)

    def observe(self):
        # XBODY uses the link axes. BODY uses inertia principal axes and is incorrect here.
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.base, velocity, 1)
        self.policy.obs_raw[:3] = velocity[:3]
        self.policy.obs_raw[3:7] = self.data.xquat[self.base]
        self.policy.obs_raw[7:19] = self.data.qpos[self.qpos]
        self.policy.obs_raw[19:31] = self.data.qvel[self.dofs]
        return self.policy.observation()

    def ground_height(self):
        x, y = self.data.xpos[self.base, :2]
        if self.terrain != 'ramp' or abs(y) > RAMP_WIDTH/2:
            return 0.
        return float(np.interp(x, [RAMP_START, RAMP_START+RAMP_RUN,
                                  RAMP_START+RAMP_RUN+PLATFORM_LENGTH, RAMP_START+2*RAMP_RUN+PLATFORM_LENGTH],
                               [0., RAMP_HEIGHT, RAMP_HEIGHT, 0.], left=0., right=0.))

    def apply_target(self):
        """Apply one physics step's delayed target using the declared torque law."""
        delayed = self.command_delay.compute(self.target)
        if self.dc_motor:
            computed = self.kp*(delayed-self.data.qpos[self.qpos])-self.kd*self.data.qvel[self.dofs]
            applied = np.clip(computed, -self.effort, self.effort)
            ids = self.dc_mask
            _, applied[ids] = dc_effort(delayed[ids], self.data.qpos[self.qpos][ids],
                self.data.qvel[self.dofs][ids], self.kp[ids], self.kd[ids],
                self.effort[ids], self.speed[ids], self.saturation[ids])
            self.data.ctrl[self.motors] = applied
            self.torque_saturations += int(np.sum(np.abs(computed-applied)>1e-5))
        else:
            self.data.ctrl[self.motors] = delayed

    def step(self, *, infer_action=None):
        obs = self.observe()
        infer = self.policy._infer if infer_action is None else infer_action
        self.target = self.policy._target_from_action(infer(obs))
        for _ in range(self.policy.decimation):
            self.apply_target()
            mujoco.mj_step(self.model, self.data)
            self.physics_steps += 1
            self.speed_exceedances += int(np.sum(np.abs(self.data.qvel[self.dofs]) > self.speed))
            if not self.dc_motor:self.torque_saturations += int(np.sum(np.abs(self.data.actuator_force[self.motors]) >= .99*self.effort))
        # Refresh sensors and body poses to the same post-step state as qpos/qvel.
        mujoco.mj_forward(self.model, self.data)
        self.policy.policy_step += 1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError('Nonfinite simulation state')
        rotation = self.data.xmat[self.base].reshape(3,3)
        self.tilt = float(np.arccos(np.clip(rotation[2,2], -1., 1.)))
        self.fallen = self.data.xpos[self.base, 2] - self.ground_height() < .2 or self.tilt > .8
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base, velocity, 0)
        yaw = np.arctan2(rotation[1,0], rotation[0,0]); c, s = np.cos(yaw), np.sin(yaw)
        body_velocity = [c*velocity[3]+s*velocity[4], -s*velocity[3]+c*velocity[4], velocity[2]]
        fz = np.zeros(2)
        force = np.zeros(6)
        for ci, contact in enumerate(self.data.contact):
            for k, foot in enumerate(self.feet):
                b1, b2 = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
                if foot in (b1, b2):
                    mujoco.mj_contactForce(self.model, self.data, ci, force)
                    fz[k] += (1. if b2 == foot else -1.) * (contact.frame.reshape(3,3).T @ force[:3])[2]
        self.rows.append([self.data.time, *self.policy.effective_cmd, *body_velocity, *self.data.xpos[self.base], self.tilt,
                          *self.target, *self.data.qpos[self.qpos], *self.data.qvel[self.dofs],
                          *self.data.actuator_force[self.motors], *fz, *self.data.xpos[self.feet, 2]])

    def report(self):
        rows = np.asarray(self.rows)
        steady = rows[rows[:,0] >= min(2., self.data.time/2)] if len(rows) else rows
        return {'run_dir': str(self.run_dir), 'observation_dim': self.policy.input_dim,
                'terrain': self.terrain, 'sim_seconds': self.data.time, 'fallen': bool(self.fallen),
                'finite_state': bool(np.isfinite(self.data.qpos).all()), 'command': self.command.tolist(),
                'physics_dt': self.model.opt.timestep, 'policy_dt': self.policy.step_dt,
                'final_position': self.data.xpos[self.base].tolist(),
                'max_world_x': float(rows[:,7].max()) if len(rows) else None,
                'ramp_exit_x': RAMP_START+2*RAMP_RUN+PLATFORM_LENGTH if self.terrain=='ramp' else None,
                'mean_velocity_yaw_frame': steady[:,4:7].mean(axis=0).tolist() if len(steady) else None,
                'joint_speed_exceedance_fraction': self.speed_exceedances/max(1, 12*self.physics_steps),
                'torque_saturation_fraction': self.torque_saturations/max(1, 12*self.physics_steps),
                'actuator_dynamics': ('colleague_dc_and_ideal_pd_explicit' if self.colleague_motor else
                    'official_pace_dc_explicit' if self.dc_motor else 'pace_implicit' if self.dep.get('pace_parameters_sha256') else 'original'),
                'dc_joint_mask': self.dc_mask.tolist(),
                'pace_parameters_sha256': self.dep.get('pace_parameters_sha256'),
                'joint_names': self.dep['joint_names'],
                'command_delay_steps': self.command_delay.delays.tolist(),
                'command_delay_seconds': (self.command_delay.delays*self.model.opt.timestep).tolist(),
                'armature': self.model.dof_armature[self.dofs].tolist(),
                'frictionloss': self.model.dof_frictionloss[self.dofs].tolist(),
                'viscous_friction': self.model.dof_damping[self.dofs].tolist(),
                'limitations': [('Official DC torque law matched; MuJoCo/PhysX contacts, integration and friction solvers differ' if self.dc_motor else 'MuJoCo implicitfast PD is an approximation of PhysX implicit drives'),
                                'PhysX hard velocity caps are monitored, not reproduced',
                                'Nominal model without training randomizations; smoke test is not hardware acceptance']}

    def save(self, folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        (folder/'report.json').write_text(json.dumps(self.report(), indent=2)+'\n')
        names = self.policy.real_joint_names
        header = ['time','cmd_vx','cmd_vy','cmd_yaw','vx','vy','yaw_rate','base_x','base_y','base_z','tilt']
        for prefix in ('target','actual','velocity','torque'):
            header += [prefix+'_'+n for n in names]
        header += ['fz_R6','fz_L6','z_R6','z_L6']
        with (folder/'tracking.csv').open('w') as stream:
            writer = csv.writer(stream); writer.writerow(header); writer.writerows(self.rows)
        if not self.rows:
            return
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rows = np.asarray(self.rows)
        fig, axes = plt.subplots(4, 3, figsize=(16,10), sharex=True)
        for i, (name, ax) in enumerate(zip(names, axes.flat)):
            ax.plot(rows[:,0], rows[:,11+i], '--', label='target')
            ax.plot(rows[:,0], rows[:,23+i], label='actual')
            ax.set_title(name); ax.grid(alpha=.3)
        axes.flat[0].legend(); fig.tight_layout(); fig.savefig(folder/'tracking.png', dpi=120); plt.close(fig)


def arrow(scene, start, end, color):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(color,dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .01, np.asarray(start,dtype=float), np.asarray(end,dtype=float))
    scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT/'deploy/policies/w1196_walk_v1_49500')
    parser.add_argument('--xml', type=Path, default=ASSET/'w1196_scene.xml')
    parser.add_argument('--terrain', choices=['flat','ramp'], default='flat')
    parser.add_argument('--check-terrain', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--duration', type=float)
    parser.add_argument('--vx', type=float, default=0.)
    parser.add_argument('--vy', type=float, default=0.)
    parser.add_argument('--yaw', type=float, default=0.)
    parser.add_argument('--save-data', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.check_terrain:
        _check_terrain(); return
    torch.set_num_threads(1)
    replay = Replay(args.run, args.xml, args.terrain, (args.vx,args.vy,args.yaw))
    duration = args.duration if args.duration is not None else (10. if args.headless else float('inf'))
    viewer = None; keys = queue.SimpleQueue(); paused = False
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(replay.model, replay.data, key_callback=keys.put)
        viewer.cam.distance = 2.; viewer.cam.elevation = -20
    print(f'{replay.policy.input_dim} observations -> 12 actions; '
          f'{1/replay.model.opt.timestep:g} Hz physics / {1/replay.policy.step_dt:g} Hz policy; {args.terrain}')
    print('Actuator:', 'colleague DC + ideal PD' if replay.colleague_motor else 'official PACE DC / explicit PD' if replay.dc_motor else ('PACE implicit' if replay.dep.get('pace_parameters_sha256') else 'original'),
          '| joint delay [ms]:', (replay.command_delay.delays*replay.model.opt.timestep*1000).tolist())
    print('W/S or 8/2 forward; A/D or 4/6 lateral; Q/E or 7/9 yaw; X/space zero; R reset; P pause.')
    try:
        while replay.data.time < duration and (viewer is None or viewer.is_running()):
            start = time.monotonic()
            while not keys.empty():
                key = keys.get()
                if key == ord('R'):
                    replay.reset(); paused = False
                elif key == ord('P'):
                    paused = not paused
                elif key in (ord('X'), ord(' ')):
                    replay.command[:] = 0.
                else:
                    bindings = {ord(k): value for letters,value in [('W8',(0,.05)),('S2',(0,-.05)),('A4',(1,.05)),('D6',(1,-.05)),('Q7',(2,.05)),('E9',(2,-.05))] for k in letters}
                    if key in bindings:
                        axis, delta = bindings[key]; replay.command[axis] += delta
                        replay.command[:] = np.clip(replay.command, replay.policy.cmd_min, replay.policy.cmd_max)
            if not paused and not replay.fallen:
                replay.step()
            if viewer is None:
                if replay.fallen: break
                continue
            with viewer.lock():
                viewer.cam.lookat[:] = replay.data.xpos[replay.base]
                viewer.user_scn.ngeom = 0
                for i, color in enumerate(([1,0,0,1],[0,1,0,1],[0,0,1,1])):
                    arrow(viewer.user_scn, np.zeros(3), np.eye(3)[i]*.5, color)
                pos = replay.data.xpos[replay.base]+[0,0,.35]
                rotation = replay.data.xmat[replay.base].reshape(3,3)
                yaw = np.arctan2(rotation[1,0],rotation[0,0]); c,s = np.cos(yaw),np.sin(yaw)
                vx,vy = replay.command[:2]
                arrow(viewer.user_scn,pos,pos+np.array([c*vx-s*vy,s*vx+c*vy,0])*.5,[.1,.9,.1,1])
                vel = np.zeros(6)
                mujoco.mj_objectVelocity(replay.model,replay.data,mujoco.mjtObj.mjOBJ_BODY,replay.base,vel,0)
                arrow(viewer.user_scn,pos,pos+np.r_[vel[3:5],0]*.5,[.1,.4,1,1])
            viewer.sync()
            time.sleep(max(0.,replay.policy.step_dt-(time.monotonic()-start)))
    finally:
        if viewer: viewer.close()
        if args.save_data: replay.save(args.save_data)
        report = replay.report()
        if args.report:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
    if args.headless and replay.fallen:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
