import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument('--report', default='reports/w1196_v1/asset_audit.json')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, Sdf

repository = Path(__file__).resolve().parents[2]
asset = repository/'source/unitree_rl_lab/unitree_rl_lab/assets/robots/w1196'
usd = asset/'w1196/w1196.usd'
urdf = ET.parse(asset/'w1196.urdf').getroot()
mjcf = ET.parse(asset/'w1196.xml').getroot()
stage = Usd.Stage.Open(str(usd))
assert stage is not None
layers, files, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd)))
cache = UsdGeom.XformCache()
bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
assert set(bodies) == {l.get('name') for l in urdf.findall('link')}

def quat_rotation(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()

fk = {'base': np.eye(4)}
for j in urdf.findall('joint'):
    origin = j.find('origin')
    t = np.eye(4)
    t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    fk[j.find('child').get('link')] = fk[j.find('parent').get('link')] @ t
base_inv = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(bodies['base'])).T)
body_report = {}
for link in urdf.findall('link'):
    name = link.get('name'); mass_api = UsdPhysics.MassAPI(bodies[name])
    inertial = link.find('inertial'); mass = float(inertial.find('mass').get('value'))
    origin = inertial.find('origin')
    com = np.fromstring(origin.get('xyz'), sep=' ')
    rot = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    attrs = {k:float(v) for k,v in inertial.find('inertia').attrib.items()}
    inertia = np.array([[attrs['ixx'],attrs['ixy'],attrs['ixz']],[attrs['ixy'],attrs['iyy'],attrs['iyz']],[attrs['ixz'],attrs['iyz'],attrs['izz']]])
    inertia = rot @ inertia @ rot.T
    diag = np.array(mass_api.GetDiagonalInertiaAttr().Get())
    principal = quat_rotation(mass_api.GetPrincipalAxesAttr().Get())
    usd_inertia = principal @ np.diag(diag) @ principal.T
    world = base_inv @ np.array(cache.GetLocalToWorldTransform(bodies[name])).T
    body_report[name] = {'urdf_mass':mass,'usd_mass':mass_api.GetMassAttr().Get(),
        'com_error_m':float(np.linalg.norm(com-np.array(mass_api.GetCenterOfMassAttr().Get()))),
        'inertia_max_abs_error':float(np.max(np.abs(inertia-usd_inertia))),
        'urdf_inertia_eigenvalues':np.linalg.eigvalsh(inertia).tolist(), 'usd_diagonal_inertia':diag.tolist(),
        'zero_pose_translation_error_m':float(np.linalg.norm(fk[name][:3,3]-world[:3,3])),
        'zero_pose_rotation_error_rad':float(Rotation.from_matrix(fk[name][:3,:3].T @ world[:3,:3]).magnitude())}

joints = {}
urdf_joints = {j.get('name'):j for j in urdf.findall('joint')}
mjcf_joints = {j.get('name'):j for j in mjcf.findall('.//joint') if j.get('name')}
for p in stage.Traverse():
    if not p.IsA(UsdPhysics.RevoluteJoint): continue
    j = UsdPhysics.RevoluteJoint(p); name = p.GetName(); u=urdf_joints[name]; m=mjcf_joints[name]
    lo,hi = np.deg2rad([j.GetLowerLimitAttr().Get(),j.GetUpperLimitAttr().Get()])
    axis=np.eye(3)['XYZ'.index(j.GetAxisAttr().Get())]
    parent_axis=quat_rotation(j.GetLocalRot0Attr().Get()) @ axis
    uaxis=np.fromstring(u.find('axis').get('xyz'),sep=' ')
    joints[name]={'usd_limit_rad':[float(lo),float(hi)],'mjcf_range_rad':np.fromstring(m.get('range'),sep=' ').tolist(),
        'urdf_type':u.get('type'),'urdf_has_limits':u.find('limit') is not None,
        'usd_parent_axis':parent_axis.tolist(),'urdf_axis':uaxis.tolist(),'axis_dot':float(parent_axis @ uaxis),
        'body0':[str(x) for x in j.GetBody0Rel().GetTargets()],'body1':[str(x) for x in j.GetBody1Rel().GetTargets()]}
collisions=[]
for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
    if not p.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get(): continue
    owner=p
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI): owner=owner.GetParent()
    collisions.append({'path':str(p.GetPath()),'owner':owner.GetName() if owner else None,'type':p.GetTypeName()})
report={'usd':str(usd),'usd_sha256':hashlib.sha256(usd.read_bytes()).hexdigest(),'urdf':str(asset/'w1196.urdf'),
    'units':UsdGeom.GetStageMetersPerUnit(stage),'up_axis':str(UsdGeom.GetStageUpAxis(stage)),
    'default_prim':str(stage.GetDefaultPrim().GetPath()),'unresolved_assets':[str(x) for x in unresolved],
    'layers':[str(x.identifier) for x in layers],'total_mass_kg':sum(v['usd_mass'] for v in body_report.values()),
    'bodies':body_report,'joints':joints,'collisions':collisions,
    'articulation_roots':[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]}
assert len(bodies) == 13 and len(joints) == 12
assert report['units'] == 1.0 and report['up_axis'] == 'Z'
assert set(report['unresolved_assets']) <= {'OmniPBR.mdl'}
for item in body_report.values():
    assert abs(item['urdf_mass'] - item['usd_mass']) < 1e-6
    assert item['com_error_m'] < 1e-6
    assert item['inertia_max_abs_error'] < 1e-7
    assert item['zero_pose_translation_error_m'] < 1e-6
    assert item['zero_pose_rotation_error_rad'] < 1e-6
    assert min(item['urdf_inertia_eigenvalues']) > 0 and min(item['usd_diagonal_inertia']) > 0
for item in joints.values():
    np.testing.assert_allclose(item['usd_limit_rad'], item['mjcf_range_rad'], rtol=0, atol=1e-6)
    assert item['axis_dot'] > 1 - 1e-6
for mesh in urdf.findall('.//mesh'):
    assert (asset / mesh.get('filename')).is_file(), mesh.get('filename')
assert len(collisions) == 12 and {item['owner'] for item in collisions} == {'Link_R6', 'Link_L6'}
report['passed'] = True
output = Path(args.report)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('bodies','joints','layers')},indent=2),flush=True)
app.close()
