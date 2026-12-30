"""Read collision capsule endpoints and radii in each W1196 sole frame."""
from pathlib import Path


def read_soles(path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(Path(path).resolve()))
    cache = UsdGeom.XformCache()
    ends, radius = [], []
    for side in ('R','L'):
        body = next(p for p in stage.Traverse() if p.GetName() == 'Link_'+side+'6' and p.HasAPI(UsdPhysics.RigidBodyAPI))
        endpoints = []
        radii = []
        for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            cap = UsdGeom.Capsule(p)
            if not cap:
                raise ValueError('Unexpected sole geometry: '+str(p.GetPath()))
            xf,_ = cache.ComputeRelativeTransform(p, body)
            assert all(abs(xf.TransformDir(v).GetLength()-1.) < 1.e-5 for v in (Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis()))
            axis = {'X':Gf.Vec3d.XAxis(), 'Y':Gf.Vec3d.YAxis(), 'Z':Gf.Vec3d.ZAxis()}[cap.GetAxisAttr().Get()]
            half = cap.GetHeightAttr().Get() / 2.
            for sign in (-1., 1.):
                endpoints.append(list(xf.Transform(axis * (sign * half))))
                radii.append(float(cap.GetRadiusAttr().Get()))
        assert len(endpoints)==12 and all(.003 < r < .004 for r in radii)
        ends.append(endpoints)
        radius.append(radii)
    return ends, radius
