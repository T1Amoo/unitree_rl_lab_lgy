"""MuJoCo input frames, Isaac history oracle, mapping, PD, and ROS parity fixtures."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch
import mujoco

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/w1196'))
from sim2sim import Replay
from rl_real_py.policy_runtime import Policy, TermGroupedHistory


def main():
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('isaac_history', ROOT.parent/'IsaacLab-v2.3.2/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    rng = np.random.default_rng(42)
    output = ROOT/'reports/w1196_deployment'; output.mkdir(exist_ok=True,parents=True)
    fixtures = {}
    for label in ('w1196_walk_v1_49500', 'w1196_walk_v2_600'):
        replay = Replay(ROOT/'deploy/policies'/label)
        p = replay.policy
        oracle = [module.CircularBuffer(n,1,'cpu') for n in p.history_lengths]
        hist = TermGroupedHistory(p.term_dims,p.history_lengths)
        for step in range(40):
            if step == 19:
                hist = TermGroupedHistory(p.term_dims,p.history_lengths)
                for b in oracle: b.reset()
            terms = [rng.normal(size=d).astype(np.float32) for d in p.term_dims]
            expected = []
            for b, value in zip(oracle,terms):
                b.append(torch.from_numpy(value)[None]); expected.append(b.buffer.numpy().ravel())
            np.testing.assert_array_equal(hist.update(terms),np.concatenate(expected))
        replay.data.qpos[3:7] = np.array([.8,.2,-.3,.4])/np.linalg.norm([.8,.2,-.3,.4])
        replay.data.qvel[3:6] = [.3,-.4,.5]
        replay.data.qpos[replay.qpos] += np.linspace(-.1,.1,12)
        replay.data.qvel[replay.dofs] = np.linspace(-.2,.2,12)
        mujoco.mj_forward(replay.model,replay.data)
        obs = replay.observe()
        np.testing.assert_allclose(p.obs_raw[:3],[.3,-.4,.5],atol=1e-7)
        np.testing.assert_allclose(p.obs_raw[:3], replay.data.sensor('imu_gyro').data,atol=1e-7)
        # Inertia axes are intentionally different: this test catches the previous BODY/XBODY bug.
        old = np.zeros(6)
        mujoco.mj_objectVelocity(replay.model,replay.data,mujoco.mjtObj.mjOBJ_BODY,replay.base,old,1)
        assert np.max(np.abs(old[:3]-p.obs_raw[:3])) > .001
        ros = Policy({'publish_rate':200,'inference_backend':'torch',
                      'joint_index_in_real':[f'{side}{i}' for side in 'LR' for i in range(1,7)]},replay.run_dir,ROOT)
        real_order = [p.real_joint_names.index(n) for n in ros.real_joint_names]
        ros.obs_raw[:7] = p.obs_raw[:7]
        ros.obs_raw[7:19] = p.obs_raw[7:19][real_order]
        ros.obs_raw[19:31] = p.obs_raw[19:31][real_order]
        np.testing.assert_array_equal(ros.observation(),obs)
        sample = np.linspace(-8,8,12,dtype=np.float32)
        target = p._target_from_action(sample)
        np.testing.assert_array_equal(ros._target_from_action(sample),target[real_order])
        replay.data.ctrl[replay.motors] = target
        mujoco.mj_forward(replay.model,replay.data)
        expected = np.clip(replay.kp*(target-replay.data.qpos[replay.qpos])-replay.kd*replay.data.qvel[replay.dofs],-replay.effort,replay.effort)
        np.testing.assert_allclose(replay.data.actuator_force[replay.motors],expected,atol=1e-8)
        inputs = rng.normal(size=(16,p.input_dim)).astype(np.float32)
        outputs = np.stack([p._infer(x) for x in inputs])
        fixtures[label+'_obs'],fixtures[label+'_actions'] = inputs,outputs
        replay.reset()
        for _ in range(3): replay.step()
        assert np.isfinite(replay.data.qpos).all()
        print('PASS',label,'Isaac history; gyro frame; ROS/SDK joint order; action clip; native PD limits')
    np.savez(output/'policy_parity.npz',**fixtures)
    (output/'shared_runtime_check.json').write_text(json.dumps({'passed':True,'runs':['v1_49500','v2_600'],
        'checks':['Isaac history startup/reset/wrap','XBODY/IMU frame','ROS joint reordering','action clip','native PD force limits']},indent=2)+'\n')


if __name__=='__main__': main()
