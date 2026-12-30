"""Compare DC clipping to official source; real inference must add no actuator model."""
import ast
import copy
from pathlib import Path
import sys
import types
import numpy as np
import pytest
import torch
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/w1196'))
from dc_motor import dc_effort
from command_delay import JointCommandDelay
from rl_real_py.deployment_config import validate_actuators

RUN=ROOT/'deploy/policies/w1196_walk_v5_5800'


@pytest.mark.parametrize('plateau', [False, True])
def test_torque_matches_installed_official_dc_source_all_quadrants(plateau):
    source=ROOT.parent/'IsaacLab-v2.3.2/source/isaaclab/isaaclab/actuators/actuator_pd.py'
    tree=ast.parse(source.read_text());methods=[]
    for c,n in [('IdealPDActuator','compute'),('DCMotor','_clip_effort')]:
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==c)
        methods.append(next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==n))
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*methods],type_ignores=[])
    ns={'torch':torch};exec(compile(ast.fix_missing_locations(module),str(source),'exec'),ns)
    rng=np.random.default_rng(42);n=2000
    arrays=[rng.normal(size=n) for _ in range(2)];target,q=arrays
    velocity=rng.uniform(-100,100,n);kp=np.full(n,300.);kd=np.full(n,5.)
    effort=np.where(np.arange(n)%2,26.,5.8);speed=np.where(np.arange(n)%2,6.,29.);stall=effort.copy()
    if plateau:
        stall=np.where(np.arange(n)%2,40.77625351993631,9.060728273797757)
    proxy=types.SimpleNamespace(stiffness=torch.tensor(kp),damping=torch.tensor(kd),effort_limit=torch.tensor(effort),
        velocity_limit=torch.tensor(speed),_saturation_effort=torch.tensor(stall),_joint_vel=torch.tensor(velocity),
        _vel_at_effort_lim=torch.tensor(speed*(1+effort/stall)))
    proxy._clip_effort=types.MethodType(ns['_clip_effort'],proxy)
    command=types.SimpleNamespace(joint_positions=torch.tensor(target),joint_velocities=torch.zeros(n),joint_efforts=torch.zeros(n))
    result=ns['compute'](proxy,command,torch.tensor(q),torch.tensor(velocity))
    raw,applied=dc_effort(target,q,velocity,kp,kd,effort,speed,stall)
    np.testing.assert_allclose(raw,proxy.computed_effort.numpy(),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(applied,result.joint_efforts.numpy(),rtol=1e-12,atol=1e-12)


def test_v5_metadata_requires_matching_frozen_parameters():
    dep=yaml.safe_load((RUN/'params/deploy.yaml').read_text());path=RUN/'pace_parameters.json'
    validate_actuators(dep,pace_parameters=path)
    with pytest.raises(ValueError):validate_actuators(dep)
    for field in ('saturation_effort','delay'):
        bad=copy.deepcopy(dep);bad['actuators']['L4'][field]=30. if field=='saturation_effort' else [1,1]
        with pytest.raises(ValueError):validate_actuators(bad,pace_parameters=path)


def test_real_v5_targets_have_no_added_delay_or_torque_compensation():
    from rl_real_py.policy_runtime import Policy
    cfg=yaml.safe_load((ROOT/'deploy/rl_real_py/configs/common.yaml').read_text())
    cfg['inference_backend']='torch'
    policy=Policy(cfg,RUN,ROOT)
    assert not hasattr(policy,'command_delay') and not hasattr(policy,'dc_motor')
    for action in [np.linspace(-.2,.2,12,dtype=np.float32),np.linspace(.2,-.2,12,dtype=np.float32)]:
        expected=(policy.action_offset+action*policy.action_scale)[policy.sim2real]
        np.testing.assert_array_equal(policy._target_from_action(action),expected)


def test_delay_reset_seeds_pose_and_delays_target_not_feedback():
    delays=np.arange(12)%7;d=JointCommandDelay(delays);initial=np.arange(12,dtype=np.float32)/10
    d.reset(initial);targets=[]
    for k in range(15):
        target=initial+k+1;targets.append(target)
        expected=np.array([initial[j] if k<delays[j] else targets[k-delays[j]][j] for j in range(12)])
        np.testing.assert_allclose(d.compute(target),expected)
    d.reset(initial);np.testing.assert_allclose(d.compute(initial),initial)


def test_v5_mujoco_has_torque_motors_without_hidden_pd():
    from sim2sim import Replay
    r=Replay(RUN)
    assert r.dc_motor
    np.testing.assert_array_equal(r.model.actuator_gainprm[r.motors,0],1.)
    np.testing.assert_array_equal(r.model.actuator_biasprm[r.motors],0.)
    np.testing.assert_array_equal(r.data.ctrl[r.motors],0.)
    r.step()
    assert r.physics_steps==4 and np.isfinite(r.data.qpos).all()


def test_colleague_mixed_torque_law_matches_original_simulator():
    import importlib.util
    from sim2sim import Replay
    source = ROOT.parent/'legs_rl_lab/source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task/task/flat/sim2sim.py'
    # Extract the actual original torque method without constructing a viewer or robot.
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='MujocoRunner')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=='_torque')
    ns={'np':np}; exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(source),'exec'),ns)
    r=Replay(ROOT/'deploy/policies/w1196_baseline2_colleague_91600')
    groups=[types.SimpleNamespace(**g) for g in r.dep['actuators'].values()]
    for g in groups:
        g.joint_ids=np.asarray(g.joint_ids)
        g.effort_limit=np.asarray(g.effort_limit)
        g.velocity_limit=np.asarray(g.velocity_limit)
    proxy=types.SimpleNamespace(cfg=types.SimpleNamespace(stiffness=r.kp,damping=r.kd,actuators=groups),effort_limit_sim=r.effort)
    rng=np.random.default_rng(16)
    for _ in range(100):
        q=rng.uniform(-1,1,12); dq=rng.uniform(-40,40,12);target=rng.uniform(-2,2,12)
        r.data.qpos[r.qpos]=q;r.data.qvel[r.dofs]=dq;r.target=target;r.command_delay.reset(target)
        proxy._joint_state=lambda:(q,dq)
        expected=ns['_torque'](proxy,r.command_delay.compute(target))
        r.apply_target()
        np.testing.assert_allclose(r.data.ctrl[r.motors],expected,rtol=1e-6,atol=2e-6)
    assert r.dc_mask.tolist()==[True]*5+[False]+[True]*5+[False]
    np.testing.assert_array_equal(r.command_delay.delays,3)
    np.testing.assert_array_equal(r.model.actuator_biasprm[r.motors],0.)
