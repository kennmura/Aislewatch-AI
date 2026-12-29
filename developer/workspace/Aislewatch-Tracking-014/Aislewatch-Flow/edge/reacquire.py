"""Conservative reacquisition of a small product image after a short gap.

Only the last few positions, the starting patch and one pre-gap frame are
consulted. All boxes and velocities use the 320x180 tracking image at 5 Hz.
A successful match resumes observation. It never supplies a destination,
creates a pickup, interpolates a location or overrides a prior conflict.
"""
from math import hypot

import numpy as np


MAX_MISSED = 4

def pilot_unique(scores, gap, *, minimum=.72, margin=.08):
    """Require a single spatial peak. Never fill in an unseen interval."""
    if not 0 <= gap <= .35 or not scores:
        return False
    a = sorted(scores, reverse=True)
    return (np.isfinite(a).all() and a[0] >= minimum and
            (len(a)==1 or a[0]-a[1]>=margin))
# Up to five template scales, three separated peaks per scale.
_SCALES = (1.0, .86, 1.16, .74, 1.32)
_NO_MATCH = (None, False)


def _center(box):
    x, y, w, h = box
    return x + w/2, y + h/2


def _prediction(history, steps):
    """Extrapolate from up to three consecutive displacements.

    Stop extrapolating across gaps. Long leaps from stationary targets and
    near-reversals after coherent motion need independent evidence.
    """
    x, y = _center(history[-1][1])
    vx, vy = [], []
    for a, b in zip(history[-2:-5:-1], history[-1:-4:-1]):
        if a[0] + 1 != b[0]:
            break
        px, py = _center(a[1])
        qx, qy = _center(b[1])
        vx.append(qx-px)
        vy.append(qy-py)
    if not vx:
        return None
    dx = .6*vx[0] + .4*float(np.median(vx))
    dy = .6*vy[0] + .4*float(np.median(vy))
    if hypot(dx, dy) > 39:
        return None
    # The search includes deceleration and moderate change in direction.
    # Its maximum supplemental radius stays independent of clip duration.
    size = max(history[-1][1][2:])
    radius = min(61, 8 + 4*steps + .42*size + .33*steps*hypot(dx, dy))
    return x + steps*dx, y + steps*dy, radius


def _overlaps(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    area = max(0,min(x+w, X+W)-max(x,X))*max(0,min(y+h, Y+H)-max(y,Y))
    return area >= .38*min(w*h, W*H)


def _preexisting(reference, template, box, previous):
    """Exclude similar stock already occupying the candidate's location."""
    import cv2
    # A carried item may pause and emerge where it disappeared.
    if _overlaps(previous, box):
        return False
    x,y,w,h = box
    a,b = max(0,x-2),max(0,y-2)
    roi = reference[b:y+h+2,a:x+w+2]
    prior = cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
    error = cv2.matchTemplate(roi,template,cv2.TM_SQDIFF_NORMED)
    return bool(np.any((prior >= .72) & (error < .14)))


def _duplicate_core(t, reference, image, box, bounds):
    """Check for twins of the moved portion of a loose automatic seed.

    When two frames of a product nearly touch, the shelf mask can enclose
    both its old and new positions. The starting patch then includes empty
    background. Matching that background must not break a tie between two
    plausible objects. The exposed source estimates which part moved.
    """
    import cv2
    seed = getattr(t, "seed", None)
    if seed is None or getattr(t, "seeded", False) or _overlaps(seed,t.box):
        return False
    sx,sy,w,h = seed
    source = reference[sy:sy+h,sx:sx+w]
    if source.shape != t.photo.shape:
        return False
    moved = (cv2.absdiff(source,t.photo).max(axis=2)>30).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(moved)[2][1:]
    if not len(stats):
        return False
    a,b,pw,ph,n = map(int,stats[stats[:,4].argmax()])
    if min(pw,ph)<6 or n<max(45,.18*w*h,.4*pw*ph) or pw*ph>.84*w*h:
        return False
    x,y,dw,dh = box
    size = round(dw*pw/w),round(dh*ph/h)
    core = cv2.resize(t.photo[b:b+ph,a:a+pw],size)
    if max(core.std((0,1)))<13:
        return False
    u,v = x+round(dw*a/w),y+round(dh*b/h)
    x1,y1,x2,y2 = bounds
    search = image[y1:y2,x1:x2]
    tex = cv2.matchTemplate(search,core,cv2.TM_CCOEFF_NORMED)
    err = cv2.matchTemplate(search,core,cv2.TM_SQDIFF_NORMED)
    # The anchor itself must resemble this part. Only use this extra check
    # to reject ambiguity, never to relax the main match or infer position.
    score = .68*tex+.32*(1-2*err)
    i,j = u-x1,v-y1
    local = score[max(0,j-2):j+3,max(0,i-2):i+3]
    if not local.size or local.max()<.76:
        return False
    cutoff = max(.75,float(local.max())-.12)
    score[(tex<.72)|(err>.14)] = -1
    mw,mh = size
    for _ in range(4):
        _,q,_,(i,j) = cv2.minMaxLoc(score)
        if q<cutoff:
            break
        score[max(0,j-mh//2):j+mh//2+1,max(0,i-mw//2):i+mw//2+1] = -1
        other = x1+i,y1+j,mw,mh
        if not _overlaps(other,(u,v,mw,mh)) and not _preexisting(reference,core,other,t.box):
            return True
    return False


def recover(t, image, index, reference=None):
    """Return ((score, xywh), False), (None, False), or (None, True) on ambiguity.

    reference must be the frame of the last accepted observation. This is a
    stricter substitute for ordinary matching when t.lost is nonzero.
    """
    import cv2
    if (t.blocked or t.stopped or not 1 <= t.lost <= MAX_MISSED or
            len(t.samples) < 2 or t.samples[-1][0]+t.lost+1 != index or
            reference is None or reference.shape != image.shape or
            image.shape != (180,320,3) or image.dtype != np.uint8 or
            reference.dtype != np.uint8):
        return _NO_MATCH
    patch = t.photo
    h,w = patch.shape[:2]
    if (min(w,h) < 7 or w*h < 80 or max(w,h) > 76 or
            patch.shape != (h,w,3) or patch.dtype != np.uint8 or
            max(patch.std((0,1))) < 13):
        return _NO_MATCH
    prediction = _prediction(t.samples, t.lost+1)
    if prediction is None:
        return _NO_MATCH
    px,py,radius = prediction
    x0,y0 = _center(t.box)
    # Allow the footprint to stop earlier than its extrapolated center.
    x1 = max(0,int(px-radius-.7*w))
    y1 = max(0,int(py-radius-.7*h))
    x2 = min(320,int(px+radius+.7*w)+1)
    y2 = min(180,int(py+radius+.7*h)+1)
    if x1>=x2 or y1>=y2:
        return _NO_MATCH
    search = image[y1:y2,x1:x2]
    peaks=[]
    for scale in _SCALES:
        p = patch if scale==1 else cv2.resize(patch,None,fx=scale,fy=scale)
        ph,pw = p.shape[:2]
        if ph>search.shape[0] or pw>search.shape[1] or min(ph,pw)<6:
            continue
        # Normalized texture and absolute colour constrain one another.
        # Confidence is a matching score, not a calibrated probability.
        texture = cv2.matchTemplate(search,p,cv2.TM_CCOEFF_NORMED)
        error = cv2.matchTemplate(search,p,cv2.TM_SQDIFF_NORMED)
        scores = .68*texture + .32*(1 - 2*error)
        scores[(texture < .74) | (error > .115)] = -1
        for _ in range(3):
            _,score,_,(i,j)=cv2.minMaxLoc(scores)
            if score < .76:
                break
            scores[max(0,j-ph//2):j+ph//2+1,max(0,i-pw//2):i+pw//2+1] = -1
            box = x1+i,y1+j,pw,ph
            x,y = _center(box)
            if (hypot(x-px,y-py)>radius or
                    hypot(x-x0,y-y0)>min(122,39*(t.lost+1))):
                continue
            if _preexisting(reference,p,box,t.box):
                continue
            if not _overlaps(box,t.box):
                delta=cv2.absdiff(reference[y1+j:y1+j+ph,x1+i:x1+i+pw],
                                  search[j:j+ph,i:i+pw])
                if (delta.max(axis=2)>20).mean()<.32:
                    continue
            peaks.append((float(min(1.,score)),box))
    if not peaks:
        return _NO_MATCH
    score,box=max(peaks)
    if score < .83:
        return _NO_MATCH
    if any(score-s<.075 and not _overlaps(box,r) for s,r in peaks):
        return None,True
    if _duplicate_core(t,reference,image,box,(x1,y1,x2,y2)):
        return None,True
    return (score,box),False
