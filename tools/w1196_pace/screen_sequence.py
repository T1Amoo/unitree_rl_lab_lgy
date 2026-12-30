"""Screen all seven trajectories for one joint in the existing nominal MuJoCo model."""
import argparse
from dataclasses import asdict
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from protocol import ROOT,NAMES,contract,write_json
from sequence import baseline7

def main():
    p=argparse.ArgumentParser();p.add_argument('--joint',choices=NAMES,required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    cfg=contract();asset=ROOT/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196'
    xml=ET.parse(asset/'w1196.xml').getroot();xml.find('compiler').set('meshdir',str(asset/'meshes'))
    base=xml.find('worldbody/body');base.remove(base.find('freejoint'));base.set('pos','0 0 1.2')
    m=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    m.opt.timestep=.001;m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.geom_contype[:]=0;m.geom_conaffinity[:]=0
    ji=np.array([mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'joint_'+n) for n in NAMES])
    qi=m.jnt_qposadr[ji];vi=m.jnt_dofadr[ji];j=NAMES.index(a.joint)
    for dst,key in [(m.dof_armature,'armature'),(m.dof_damping,'viscous_friction'),(m.dof_frictionloss,'friction')]:dst[vi]=cfg[key]
    center=np.array(cfg['default_joint_pos']);kp=np.array(cfg['stiffness']);kd=np.array(cfg['damping']);caps=np.array(cfg['effort'])
    rows=[]
    for name,role,spec in baseline7(a.joint):
        d=mujoco.MjData(m);d.qpos[qi]=center;mujoco.mj_forward(m,d)
        peaks=np.zeros((3,12));saturation=np.zeros(12);cmd=center.copy()
        for k in range(int(spec.total/.001)):
            if k%5==0:cmd=spec.target(center,k*.001)
            raw=kp*(cmd-d.qpos[qi])-kd*d.qvel[vi]
            peaks=np.maximum(peaks,np.array([np.abs(raw),np.abs(d.qvel[vi]),np.abs(cmd-d.qpos[qi])]))
            saturation+=np.abs(raw)>=caps;d.qfrc_applied[vi]=np.clip(raw,-caps,caps);mujoco.mj_step(m,d)
        assert np.isfinite(peaks).all() and not np.any(saturation) and np.max(peaks[1])<1.5 and np.max(peaks[2])<.12
        rows.append({'name':name,'role':role,'chirp':asdict(spec),'nominal_peak_PD_demand_Nm':float(peaks[0,j]),
            'nominal_peak_actual_speed_rad_s':float(peaks[1,j]),'nominal_peak_tracking_error_rad':float(peaks[2,j]),
            'all_joint_peak_effort_fraction':float(np.max(peaks[0]/caps)),
            'all_joint_peak_speed_rad_s':float(np.max(peaks[1])),'nominal_saturation':False})
    write_json(a.output,{'joint':a.joint,'passed':True,'scope':'Offline nominal fixed-base model; no hardware torque measurement or guaranteed bound',
        'cases':rows,'contract':cfg})
    for row in rows:print(row['name'],row['nominal_peak_PD_demand_Nm'],row['nominal_peak_actual_speed_rad_s'])

if __name__=='__main__':main()
