"""Local image diagnostics, deliberately unaware of labels, destination or identity."""
import math

import cv2 as cv
import numpy as np

COUNT = 12
REST = 4
DELTA = 16


def geometry(box, w, h):
    if not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(i) is not int for i in box):
        return False
    a,b,c,d = box
    return 0 <= a < c <= w and 0 <= b < d <= h and min(c-a,d-b) >= 24


def iou(a, b):
    if not a or not b:
        return 0.
    x,y,r,s = a
    l,t,u,v = b
    z = max(0,min(u,r)-max(l,x))*max(0,min(v,s)-max(t,y))
    return z / ((r-x)*(s-y)+(u-l)*(v-t)-z)


def change(old, new):
    return np.max(cv.absdiff(old, new), axis=2) > DELTA


def stability(frames, core, side):
    gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in frames[-REST:]]
    end = gray[-1]
    gx = cv.Sobel(end, cv.CV_32F,1,0)
    gy = cv.Sobel(end, cv.CV_32F,0,1)
    use = core & (cv.magnitude(gx,gy) > 32)
    textured = float(use.sum()/core.sum())
    error = [float(change(im,frames[-1])[core].mean()) for im in frames[-REST:-1]]
    flow = []
    if textured >= .05:
        for earlier in gray[:-1]:
            # Evaluate where the annotated item is visible in the current image.
            vec = cv.calcOpticalFlowFarneback(end,earlier,None,.5,3,15,3,5,1.2,0)
            motion = np.linalg.norm(vec[use], axis=1)
            flow.append(float(np.percentile(motion,75)/side))
    ok = bool(flow) and max(error) <= .15 and max(flow) <= .04
    return dict(rest=ok, texture=textured, changed=error, flow75=flow)


def retreat(frames, distance, side):
    """Follow moving components out from the endpoint, then require visible space.

    A component can disappear or fragment. Do not continue through a missing
    interval. A nearby second moving component vetoes the recent gap.
    """
    kernel = np.ones((3,3),np.uint8)
    connect = np.ones((5,5),np.uint8)
    reach = max(2,math.ceil(.1*side))
    adjacent = cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*reach+1,2*reach+1))
    chain = np.zeros(distance.shape,np.uint8)
    trace = []
    for previous,current in zip(frames,frames[1:]):
        m = cv.morphologyEx(change(current,previous).astype('uint8'),cv.MORPH_OPEN,kernel)
        m = cv.morphologyEx(m,cv.MORPH_CLOSE,connect)
        n,lab,stats,_ = cv.connectedComponentsWithStats(m)
        reachable = cv.dilate(chain,adjacent)
        chain.fill(0)
        nearest = None
        gap = None
        start = False
        for j in range(1,n):
            x,y,w,h,area = stats[j]
            if area < .02*side*side:
                continue
            sl = np.s_[y:y+h,x:x+w]
            member = lab[sl] == j
            ds = distance[sl][member]
            low = float(ds.min())
            nearest = low if nearest is None else min(nearest,low)
            # A plain translating surface can expose only its leading edge.
            # Require a long edge until the final two intervals, when the
            # component itself must visibly extend into the outer ring.
            extent = float(ds.max()) if len(trace) >= COUNT-3 else max(w,h)/side
            if extent < .35 or low > 1.:
                continue
            seed = low <= .04
            if seed or np.any(reachable[sl][member]):
                chain[sl][member] = 1
                start = start or seed
                gap = low if gap is None else min(gap,low)
        trace.append(dict(near=nearest,connected=gap,seed=start))
    # Last two intervals must both show the moving component away from the target.
    ok = all(t["connected"] is not None and t["near"] >= .1 for t in trace[-2:])
    return dict(withdrawal=ok, trace=trace)


def probe(frames, box):
    """Never produces a release, closure or class. Input is a sequence of BGR frames."""
    def unknown(reason):
        return dict(rest=False,withdrawal=False,signal=False,reason=[reason])
    if len(frames) != COUNT:
        return unknown("length")
    if any(not isinstance(f,np.ndarray) or f.dtype != np.uint8 or f.ndim != 3 or
           f.shape[2] != 3 or f.shape != frames[0].shape for f in frames):
        return unknown("format")
    H,W = frames[0].shape[:2]
    if not geometry(box,W,H):
        return unknown("box")
    l,t,r,b = box
    w,h = r-l,b-t
    side = min(w,h)
    if min(l,t,W-r,H-b) < .10*side:
        return unknown("clipped_context")
    pad = math.ceil(1.5*side)
    left,top,right,bottom = max(0,l-pad),max(0,t-pad),min(W,r+pad),min(H,b+pad)
    raw = [f[top:bottom,left:right] for f in frames]
    if any(np.array_equal(x,y) for x,y in zip(raw,raw[1:])):
        return unknown("repeat")
    y,x = np.ogrid[top:bottom,left:right]
    dx = np.maximum(0,np.maximum(l-x,x-r+1))
    dy = np.maximum(0,np.maximum(t-y,y-b+1))
    dist = np.hypot(dx,dy)/side
    core = ((2*x+1-r-l)/w)**2 + ((2*y+1-t-b)/h)**2 <= .85**2
    imgs = [cv.GaussianBlur(m,(5,5),1.) for m in raw]
    rest = stability(imgs,core,side)
    separation = retreat(imgs,dist,side)
    reason = [key for key,res in (("rest",rest),("withdrawal",separation)) if not res[key]]
    return dict(signal=not reason,reason=reason,**rest,**separation)


def paired(frames, boxes):
    a,b = boxes
    values = [probe(frames,box) for box in boxes]
    same = iou(a,b) if all("trace" in v for v in values) else None
    def both(key):
        return same is not None and same >= .5 and all(v[key] for v in values)
    return dict(views=values,box_agreement=same,rest=both("rest"),
                withdrawal=both("withdrawal"),signal=both("signal"))
