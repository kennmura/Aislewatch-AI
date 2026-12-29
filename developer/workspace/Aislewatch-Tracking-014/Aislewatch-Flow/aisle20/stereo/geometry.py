"""Calibrated two-camera arithmetic for normalized, fixed-plane engineering rigs."""
from dataclasses import dataclass
from math import isfinite
import numpy as np

from aisle16.placement16 import Zone, _box, _index, _number

IMAGE_TOL=.002
CLOCK_TOL=.005
DEPTH_TOL=.02


class Unclear(ValueError):
    pass


def need(condition,reason):
    if not condition:
        raise Unclear(reason)


@dataclass(frozen=True)
class Anchor:
    world: tuple
    primary: tuple
    secondary: tuple


@dataclass(frozen=True)
class Plane:
    key: str
    kind: str
    # Surveyed, axis-aligned face in world units (left,top,right,bottom,depth).
    bounds: tuple
    secondary_box: tuple


@dataclass(frozen=True)
class Rig:
    controls: tuple
    check_points: tuple
    planes: tuple
    pulses: tuple


@dataclass(frozen=True)
class Witness:
    timestamp: float
    products: tuple


def _vec(p,n):
    need(type(p) is tuple and len(p)==n,"invalid_point")
    return np.array([_number(x) for x in p])


def _project(matrix,world):
    x,y,z=matrix@np.r_[world,1.]
    need(z>1e-8 and isfinite(z),"camera_depth")
    return np.array([x/z,y/z])


def _fits(a,b):
    return np.max(np.abs(np.asarray(a)-np.asarray(b)))<=IMAGE_TOL


def _fit(anchors,view):
    equations=[]
    for ref in anchors:
        p=np.r_[_vec(ref.world,3),1.]
        x,y=_vec(getattr(ref,view),2)
        zeros=np.zeros(4)
        equations.extend((np.r_[p,zeros,-x*p],np.r_[zeros,p,-y*p]))
    _,s,vt=np.linalg.svd(np.array(equations),full_matrices=False)
    need(s[-2]>1e-5*s[0],"degenerate_anchors")
    matrix=vt[-1].reshape(3,4)
    if matrix[2]@np.r_[anchors[0].world,1.]<0:
        matrix=-matrix
    need(np.linalg.cond(matrix[:,:3])<1e5,"singular_camera")
    return matrix,-np.linalg.solve(matrix[:,:3],matrix[:,3])


def _image(matrix,bounds):
    l,t,r,b,z=_vec(bounds,5)
    need(l<r and t<b and z>0,"zone_extent")
    corners=[_project(matrix,(x,y,z)) for x,y in ((l,t),(r,t),(r,b),(l,b))]
    x,y=corners[0]
    a,c=corners[2]
    need(x<a and y<c and _fits(corners[1],(a,y)) and _fits(corners[3],(x,c)),
         "unsupported_orientation")
    return (x,y,a,c)


def clocks(rig,first,last):
    need(type(rig.pulses) is tuple and len(rig.pulses)==3,"missing_sync")
    pulses=[tuple(_vec(p,2)) for p in rig.pulses]
    a,b=zip(*pulses)
    need(a[0]<=first<a[1]<last<=a[2] and b[0]<b[1]<b[2],"sync_span")
    delays=[v-u for u,v in pulses]
    need(max(delays)-min(delays)<=CLOCK_TOL,"clock_drift")
    return float(sorted(delays)[1])


def calibrate(rig,zones):
    need(len(rig.controls)==8 and len(rig.check_points)==4,"missing_anchors")
    refs=rig.controls+rig.check_points
    need(len({r.world for r in refs})==len(refs),"reused_anchor")
    cameras=[_fit(rig.controls,k) for k in ("primary","secondary")]
    for (matrix,_),view in zip(cameras,("primary","secondary")):
        for ref in refs:
            point=_vec(getattr(ref,view),2)
            need(np.all((0<=point)&(point<=1)) and _fits(_project(matrix,_vec(ref.world,3)),point),
                 "anchor_alignment")
    need(np.linalg.norm(cameras[0][1]-cameras[1][1])>=.1,"common_viewpoint")
    primary=_index(zones)
    depth={}
    secondary={}
    need(len(rig.planes)==len(primary),"zone_coverage")
    for plane in rig.planes:
        k=plane.key
        need(k in primary and k not in depth and plane.kind==primary[k].kind,"zone_identity")
        other=Zone(k,plane.kind,_box(plane.secondary_box))
        for (matrix,_),observed in zip(cameras,(primary[k],other)):
            need(_fits(_image(matrix,plane.bounds),observed.box),"zone_alignment")
        depth[k]=plane.bounds[4]
        secondary[k]=other
    return cameras,depth,secondary


def _triangulate(cameras,pa,pb):
    equations=[]
    for (matrix,_),p in zip(cameras,(pa,pb)):
        equations.extend((matrix[0]-p[0]*matrix[2],matrix[1]-p[1]*matrix[2]))
    eq=np.array(equations)
    world,_,rank,_=np.linalg.lstsq(eq[:,:3],-eq[:,3],rcond=None)
    need(rank==3 and np.isfinite(world).all(),"degenerate_rays")
    rays=[]
    for (matrix,origin),p in zip(cameras,(pa,pb)):
        need(_fits(_project(matrix,world),p),"reprojection")
        ray=world-origin
        rays.append(ray/np.linalg.norm(ray))
    need(np.linalg.norm(np.cross(*rays))>=.05,"weak_parallax")
    return world


def product_depth(cameras,primary,secondary):
    def points(box):
        l,t,r,b=_box(box)
        return ((l,t),(r,t),(r,b),(l,b),((l+r)/2,(t+b)/2))
    world=[_triangulate(cameras,u,v) for u,v in zip(points(primary),points(secondary))]
    depth=[float(p[2]) for p in world]
    need(min(depth)>0 and max(depth)-min(depth)<=DEPTH_TOL,"inconsistent_corners")
    return depth[-1]
