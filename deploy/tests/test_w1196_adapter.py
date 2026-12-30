"""Actual ROS-runtime ONNX inference and hardware-independent adapter checks."""
from pathlib import Path
import copy
import numpy as np
import pytest
from rl_real_py.deployment_config import load_settings, validate_actuators
from rl_real_py.policy_runtime import Policy
from rl_real_py.hardware_adapter import joint_order, imu_to_body

ROOT = Path(__file__).resolve().parents[2]


def test_humble_onnx_matches_biped_torchscript():
    fixtures = np.load(ROOT/'reports/w1196_deployment/policy_parity.npz')
    cfg, _, root = load_settings(ROOT/'deploy/rl_real_py/configs/common.yaml')
    for name in ('w1196_walk_v1_49500','w1196_walk_v2_600'):
        p = Policy(cfg,root/'deploy/policies'/name,root)
        actual = np.stack([p._infer(obs) for obs in fixtures[name+'_obs']])
        np.testing.assert_allclose(actual,fixtures[name+'_actions'],rtol=2e-4,atol=2e-5)


def test_joint_names_and_mount_rotation():
    names = [f'{s}{i}' for s in 'LR' for i in range(1,7)]
    assert joint_order(list(reversed(names)), names) == list(reversed(range(12)))
    with pytest.raises(ValueError): joint_order(['L1']*12,names)
    q, omega = imu_to_body([0,1,0,0],[1,2,3],[0,1,0,0])
    np.testing.assert_allclose(q,[1,0,0,0]); np.testing.assert_allclose(omega,[1,-2,-3])
    q, omega = imu_to_body([1,0,0,0],[1,2,3],[1,0,0,0])
    np.testing.assert_allclose(q,[1,0,0,0]); np.testing.assert_allclose(omega,[1,2,3])


@pytest.mark.parametrize('change',['gain','delay','torque','encoder','dc_motor'])
def test_actuator_changes_are_rejected(change):
    cfg,_,root = load_settings(ROOT/'deploy/rl_real_py/configs/common.yaml')
    # Keep the legacy implicit-PD rejection cases independent of the selected
    # live model; official V5 DC metadata has separate coverage.
    run = ROOT/'deploy/policies/w1196_walk_v4_17000'
    cfg['tasks'] = {'walk': str(run), 'crouch': None, 'rise': None}
    p = Policy(cfg,run,root); dep=copy.deepcopy(p.deploy)
    if change=='gain': dep['stiffness'][0]=200.
    if change=='delay': dep['actuators']['legs']['delay']=[1,5]
    if change=='torque': dep['actuators']['legs']['effort_limit_sim'][0]=30.
    if change=='encoder': dep['encoder_zero_bias']=True
    if change=='dc_motor': dep['actuators']['legs']['torque_model']='dc_motor'
    pace_path = run/'pace_parameters.json' if p.deploy.get('pace_parameters_sha256') else None
    with pytest.raises(ValueError): validate_actuators(dep, pace_parameters=pace_path)
