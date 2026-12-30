"""Offline nominal-model screening for R1 trials; never connects to ROS or hardware."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from protocol import ROOT,NAMES,Chirp,contract,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=contract();asset=ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196'
    tree=ET.parse(asset/'w1196.xml');xml=tree.getroot()
    xml.find('compiler').set('meshdir',str(asset/'meshes'))
    base=xml.find('worldbody/body');base.remove(base.find('freejoint'));base.set('pos','0 0 1.2')
    model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    model.opt.timestep=.001;model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.geom_contype[:]=0;model.geom_conaffinity[:]=0
    joint_ids=np.array([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'joint_'+n) for n in NAMES])
    assert model.nv==12 and np.min(joint_ids)>=0
    qi=model.jnt_qposadr[joint_ids];vi=model.jnt_dofadr[joint_ids]
    for dst,src in [(model.dof_armature,'armature'),(model.dof_damping,'viscous_friction'),
                    (model.dof_frictionloss,'friction')]:dst[vi]=cfg[src]
    center=np.asarray(cfg['default_joint_pos']);kp=np.asarray(cfg['stiffness']);kd=np.asarray(cfg['damping'])
    effort=np.asarray(cfg['effort']);j=NAMES.index('R1');data=mujoco.MjData(model)
    cases=[]
    for label,freq,amp in [('R1_2Hz_A005',2.,.05),('R1_3Hz_A004',3.,.04),
                           ('R1_4Hz_A003',4.,.03),('R1_2Hz_A003',2.,.03),('R1_3Hz_A003',3.,.03)]:
        spec=Chirp(joint='R1',amplitude=amp,f0=freq,f1=freq,duration=20.,before=2.,after=2.,taper=3.)
        spec.check_window(center,-.16,-.04)
        mujoco.mj_resetData(model,data);data.qpos[qi]=center;mujoco.mj_forward(model,data)
        maximum=np.zeros(12);speed=np.zeros(12);error=np.zeros(12);saturated=np.zeros(12)
        command=center.copy();steps=int(round(spec.total/model.opt.timestep))
        for k in range(steps):
            if k%5==0:command=spec.target(center,k*model.opt.timestep)
            raw=kp*(command-data.qpos[qi])-kd*data.qvel[vi]
            data.qfrc_applied[vi]=np.clip(raw,-effort,effort)
            maximum=np.maximum(maximum,np.abs(raw));speed=np.maximum(speed,np.abs(data.qvel[vi]))
            error=np.maximum(error,np.abs(command-data.qpos[qi]));saturated+=np.abs(raw)>=effort
            mujoco.mj_step(model,data)
        result={'label':label,'chirp':asdict(spec),'clearance_window':[-.16,-.04],
                'target_peak_speed_rad_s':spec.peak_speed(),
                'target_speed_fraction_of_6_rad_s':spec.peak_speed()/6.,
                'steady_target_peak_acceleration_rad_s2':amp*(2*np.pi*freq)**2,
                'nominal_model_R1_peak_pd_demand_Nm':float(maximum[j]),
                'nominal_model_R1_peak_pd_fraction_of_26_Nm':float(maximum[j]/effort[j]),
                'nominal_model_R1_peak_measured_speed_rad_s':float(speed[j]),
                'nominal_model_R1_peak_tracking_error_rad':float(error[j]),
                'nominal_model_all_joint_peak_pd_fraction':(maximum/effort).tolist(),
                'nominal_model_all_joint_saturation_fraction':(saturated/steps).tolist()}
        assert np.isfinite(maximum).all() and np.max(error)<.12 and np.max(speed)<1.5
        assert np.max(saturated)==0,'Nominal model saturates; revise trial before hardware'
        cases.append(result);print(json.dumps(result),flush=True)
    write_json(a.output/'plan.json',{'joint':'R1','limits_reference':'w1196_cfg.py: joints 1..5: 26 Nm, 6 rad/s; joint 6: 5.8 Nm, 29 rad/s. URDF has no limit tags.',
        'reference_sources':['https://example.invalid/technical-reference/',
            'https://example.invalid/technical-reference/','https://example.invalid/technical-reference/',
            'https://arxiv.org/html/2509.06342v1'],
        'scope':'Design screening only. Nominal MuJoCo XML fixed base, no contact, no fitted parameters. Model PD demand is not calibrated hardware torque.',
        'cases':cases,'automatic_sequence':False,'next_case':cases[0]['label'],
        'fit_parameters':['armature','viscous_friction','coulomb_friction_static_equals_dynamic','command_delay_0_to_30ms_at_5ms_steps'],
        'fixed_parameters':['PD','effort and velocity limits','encoder bias zero','1:1 mapping'],
        'future_holdout':{'description':'Separate unseen chirp; never used to select parameters','amplitude':.025,'f0':.3,'f1':3.7,'duration':30},
        'acceptance':'Check data quality, frequency response, nonlinearity, unseen trajectory error and parameter sensitivity. Weakly identifiable parameters remain uncertain.'})


if __name__=='__main__':main()
