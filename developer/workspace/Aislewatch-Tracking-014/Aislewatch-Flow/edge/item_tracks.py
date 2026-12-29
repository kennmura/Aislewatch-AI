"""Bounded, local product proposals for a calibrated, fixed camera.

Track appearance patches, never people. Even a strong match is a suggestion.
Inputs are the YUV frames from vision._frames and normalized letterboxed boxes.
"""
from collections import deque
from math import dist
from dataclasses import dataclass, field
import numpy as np

from . import vision, reacquire, shelf_evidence

W,H,FPS=320,180,vision.FPS
MAX_TRACKS=12
MAX_FRAMES=24*FPS
DWELL=4
GAP=reacquire.MAX_MISSED
BASKET="Basket"


def rect(box):
    try:
        x,y,w,h=map(float,box)
        if not (0<=x<1 and 0<=y<1 and w>=.025 and h>=.025 and
                x+w<=1.000001 and y+h<=1.000001):
            raise ValueError()
        return round(x*W),round(y*H),round(w*W),round(h*H)
    except (TypeError,ValueError,OverflowError):
        raise vision.VisionError("Draw a visible rectangle in the camera preview.") from None


def center(r):
    x,y,w,h=r
    return x+w/2,y+h/2


def overlap(a,b):
    x,y,w,h=a
    X,Y,U,V=b
    return max(0,min(x+w,X+U)-max(x,X))*max(0,min(y+h,Y+V)-max(y,Y))


def crop(a,r):
    x,y,w,h=r
    return a[y:y+h,x:x+w]


def region(r,zones):
    # Most of the actual patch, not only its center, must be inside.
    keys=[k for k,b in zones.items() if overlap(r,b)>=.72*r[2]*r[3]]
    return keys[0] if len(keys)==1 else None


def signature(patch):
    import cv2
    a=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([a],[0,1,2],None,[12,3,4],[0,180,0,256,0,256]).ravel()
    return hist/hist.sum()


def _expand(r,amount):
    x,y,w,h=r
    a,b=max(0,x-amount),max(0,y-amount)
    return a,b,min(W,x+w+amount)-a,min(H,y+h+amount)-b


def _similar(a,b):
    return float(np.sqrt(a*b).sum())


def _delta(a,b):
    import cv2
    return cv2.absdiff(a,b).max(axis=2)


def _near(r,hands):
    x,y,w,h=r
    return any(dist(center(r),p)<max(13,.65*max(w,h)+6) for p in hands)


@dataclass
class _Track:
    source: str
    seed: tuple
    photo: np.ndarray
    sig: np.ndarray
    samples: list=field(default_factory=list)
    left: bool=False
    lost: int=0
    blocked: bool=False
    hand: bool=False
    departed: int|None=None
    seeded: bool=False
    stopped: bool=False
    @property
    def box(self):
        return self.samples[-1][1] if self.samples else self.seed

    def matches(self,image,initial=False):
        """Return two spatially distinct template peaks for ambiguity rejection."""
        import cv2
        r=self.box
        x,y,w,h=_expand(r, 48 if initial else 39+15*self.lost)
        search=image[y:y+h,x:x+w]
        peaks=[]
        ratio=r[2]/self.photo.shape[1]
        extra=(.74,) if ratio<.82 else ((1.32,) if ratio>1.22 else ())
        for scale in ((1.,) if initial else (1.,.86,1.16)+extra):
            patch=self.photo if scale==1 else cv2.resize(self.photo,None,fx=scale,fy=scale)
            ph,pw=patch.shape[:2]
            if ph>h or pw>w:
                continue
            # Normalized color distance protects against brightness scale changes.
            matrix=cv2.matchTemplate(search,patch,cv2.TM_SQDIFF_NORMED)
            for _ in range(2 if scale==1 else 1):
                error,_,(i,j),_=cv2.minMaxLoc(matrix)
                if error>.235:
                    break
                b=(x+i,y+j,pw,ph)
                c=_similar(self.sig,signature(crop(image,b)))
                if c>.44 and (not initial or dist(center(b),center(self.seed))>=max(3,.34*min(pw,ph))):
                    score=1-error*1.9-(1-min(c,1))*.43
                    if score>=.57:
                        peaks.append((score,b))
                matrix[max(0,j-ph//2):j+ph//2+1,max(0,i-pw//2):i+pw//2+1]=1.
        if not peaks:
            return None,False
        peaks.sort(reverse=True)
        score,best=peaks[0]
        # Never pick the nearest of two equally plausible, separated instances.
        tie=any(score-s<.06 and overlap(best,b)<.25*b[2]*b[3] for s,b in peaks[1:])
        return (score,best),tie


class Tracker:
    """One calibrated view. Optional model evidence uses normalized wrist points.

    shelves maps physical shelf names to xywh. products is an optional list of
    exact initial item rectangles. When provided it restricts tracking to those
    patches. The fixed basket is optional. No pixels are recorded to disk here.
    """
    def __init__(self,shelves,basket=None,products=None):
        if (not isinstance(shelves,dict) or not 1<=len(shelves)<=5 or
            any(not isinstance(k,str) or not k.strip() or len(k)>60 or k==BASKET for k in shelves)):
            raise vision.VisionError("Name one to five shelves distinctly from the basket.")
        self.shelves={k:rect(r) for k,r in shelves.items()}
        self.zones=dict(self.shelves)
        if basket is not None:
            self.zones[BASKET]=rect(basket)
        for name,r in self.zones.items():
            if any(overlap(r,b)>max(r[2:]+b[2:]) for k,b in self.zones.items() if name!=k):
                raise vision.VisionError("Choose separate zones without overlapping areas.")
        self.manual=[rect(p) for p in (products or [])]
        if (len(self.manual)>MAX_TRACKS or any(region(p,self.shelves) is None or
            min(p[2:])<5 or max(p[2:])>76 for p in self.manual)):
            raise vision.VisionError("Select up to 12 small visible products on the shelves.")
        self.evidence=shelf_evidence.Evidence(self.shelves)
        self.recent=deque(maxlen=GAP+1)
        self.initial=[]
        self.tracks=[]
        self.index=-1
        self.previous_hands=[]
        self.interrupted=False
        self.total=0

    def _seeds(self,image,hands):
        """Find compact, previously stable patches that just changed on a shelf."""
        import cv2
        if self.manual or len(self.recent)<2 or self.total>=80:
            return []
        prior=self.recent[-1]
        change=_delta(prior,image)>26
        still=_delta(prior,self.recent[-2])<20
        mask=((change & still).astype(np.uint8)*255)
        kernel=np.ones((3,3),np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
        candidates=[]
        for name,area in self.shelves.items():
            part=crop(mask,area)
            if (part>0).mean()>.48:
                continue
            _,_,stats,_=cv2.connectedComponentsWithStats(part)
            for x,y,w,h,n in stats[1:]:
                if n<30 or n<.29*w*h or min(w,h)<5 or max(w,h)>60 or max(w,h)>4*min(w,h):
                    continue
                b=(int(x)+area[0],int(y)+area[1],int(w),int(h))
                if any(overlap(b,t.box)>.2*w*h or overlap(b,t.seed)>.35*w*h
                       for t in self.tracks if not t.stopped):
                    continue
                patch=crop(prior,b)
                if np.max(patch.std((0,1)))<8 and np.max(patch.mean((0,1)))-np.min(patch.mean((0,1)))<25:
                    continue
                hand=_near(b,hands+self.previous_hands)
                candidates.append((int(hand),int(n),name,b))
        return sorted(candidates,reverse=True)[:6]

    def _start(self,b,name,frame,i,hand=False,manual=False):
        patch=crop(frame,b).copy()
        t=_Track(name,b,patch,signature(patch),hand=hand,seeded=manual)
        t.samples.append((i,b,1.,name,hand))
        return t

    def step(self,raw,index,hands=()):
        import cv2
        if index!=self.index+1 or index>=MAX_FRAMES or len(raw)!=vision.NBYTES:
            raise vision.VisionError("Use ordered frames from a clip of up to 24 seconds.")
        self.index=index
        frame=cv2.cvtColor(np.frombuffer(raw,np.uint8).reshape(vision.H*3//2,vision.W),
                            cv2.COLOR_YUV2BGR_I420)
        image=cv2.resize(frame,(W,H),interpolation=cv2.INTER_AREA)
        wrists=[(float(x)*W,float(y)*H) for x,y in hands if 0<=x<=1 and 0<=y<=1]
        if not index:
            self.tracks=[self._start(p,region(p,self.shelves),image,0,manual=True) for p in self.manual]
        if self.recent and (_delta(image,self.recent[-1])>40).mean()>.48:
            # A view cut invalidates both the calibration and ongoing observations.
            self.interrupted=True
            for t in self.tracks:
                t.blocked=t.stopped=True
        if not self.manual and not self.interrupted and index<50:
            self.evidence.observe(image,index)
        if not self.interrupted and index:
            matches=[]
            for t in self.tracks:
                if t.stopped:
                    continue
                if t.lost:
                    hit,tie=reacquire.recover(t,image,index,self.recent[-1-t.lost])
                else:
                    hit,tie=t.matches(image)
                if tie:
                    t.blocked=True
                if not hit or tie:
                    t.lost+=1
                    if t.lost>GAP:
                        t.stopped=True
                    continue
                matches.append((t,hit))
            # One observed patch cannot account for two pickups.
            for t,(score,b) in matches:
                if any(u is not t and overlap(b,other)>.45*min(b[2]*b[3],other[2]*other[3])
                       for u,(_,other) in matches):
                    t.blocked=t.stopped=True
                    continue
                self._observe(t,b,score,wrists)
            for hand,_,name,b in self._seeds(image,wrists):
                if len(self.tracks)>=MAX_TRACKS or self.total>=80:
                    break
                self.total+=1
                t=self._start(b,name,self.recent[-1],index-1,bool(hand))
                hit,tie=t.matches(image,initial=True)
                if not hit or tie:
                    continue
                score,now=hit
                if score<(.64 if hand else .72):
                    continue
                if any(overlap(now,u.box)>.35*now[2]*now[3] for u in self.tracks if not u.stopped):
                    continue
                # A match already visible at its new position is likely a duplicate.
                if (_delta(crop(self.recent[-1],now),crop(image,now))>20).mean()<.25:
                    continue
                self._observe(t,now,score,wrists)
                self.tracks.append(t)
            self.tracks=[t for t in self.tracks if not t.stopped or t.left]
        if index<3:
            self.initial.append(image)
        self.previous_hands=wrists
        self.recent.append(image)

    def _observe(self,t,b,score,hands):
        where=region(b,self.zones)
        contact=_near(b,hands)
        t.hand=t.hand or contact
        t.lost=0
        t.samples.append((self.index,b,score,where,contact))
        if not t.left and where!=t.source and overlap(b,self.shelves[t.source])<.35*b[2]*b[3]:
            t.left=True
            t.departed=self.index

    def shelf_change(self):
        """A persistent local change remains a separate, much weaker review cue."""
        import cv2
        if self.index<6 or self.interrupted:
            return None
        def stable(triple):
            a,b,c=triple
            return b,(_delta(a,b)<20)&(_delta(b,c)<20)&(_delta(c,a)<20)
        before,a=stable(self.initial)
        after,b=stable(list(self.recent)[-3:])
        diff=_delta(before,after)
        mask=((diff>32)&a&b).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        changes=[]
        for name,area in self.shelves.items():
            local=crop(mask,area)
            if local.mean()>.32:
                continue
            _,_,stats,_=cv2.connectedComponentsWithStats(local)
            for x,y,w,h,n in stats[1:]:
                if min(w,h)<6 or max(w,h)>58 or n<56 or n<.38*w*h:
                    continue
                r=(int(x)+area[0],int(y)+area[1],int(w),int(h))
                if max(crop(before,r).std((0,1)))<12:
                    continue
                changes.append((int(n),name,r))
        if not changes:
            return None
        _,name,(x,y,w,h)=max(changes)
        return dict(source=name,box=[x/W,y/H,w/W,h/H],verified=False,
                    reason=f"{name} changed. No continuous product path was confirmed. Check the original clip.")

    def diagnostics(self):
        flags=shelf_evidence.audit_signals(self)
        flags["proposals"]=len(self.finish())
        return flags

    def finish(self):
        rows=[]
        for t in self.tracks:
            if not t.left:
                continue
            after=[p for p in t.samples if p[0]>=t.departed]
            # Require evidence after departure, even for an unresolved pickup.
            if len(after)<2 or (not t.seeded and not t.hand and
                    (len(after)<3 or np.mean([p[2] for p in after])<.71)):
                continue
            tail=after[-DWELL:]
            zone=tail[-1][3]
            settled=(not t.blocked and len(tail)==DWELL and zone is not None and
                     tail[-1][0]==self.index and tail[0][0]==self.index-DWELL+1 and
                     all(z==zone and q>=.69 and not contact and
                         dist(center(b),center(tail[-1][1]))<=3.5 for _,b,q,z,contact in tail))
            if settled and zone==t.source:
                # A door edge or repeated pattern can briefly shift and snap back.
                # Only suggest a same-shelf return after a sustained departure.
                outside={i for i,b,_,_,_ in after if
                         overlap(b,self.shelves[t.source])<.35*b[2]*b[3]}
                settled=any(i+1 in outside and i+2 in outside for i in outside)
            if not settled:
                zone=None
            state="basket" if zone==BASKET else ("shelf" if zone else "open")
            points=[[round(i/FPS,2),round(x/W,5),round(y/H,5),round(w/W,5),round(h/H,5)]
                    for i,(x,y,w,h),_,_,_ in t.samples]
            rows.append(dict(id=len(rows)+1,source=t.source,start=t.departed/FPS,
                             end=t.samples[-1][0]/FPS,destination=zone,state=state,
                             signature=t.sig.tolist(),points=points,blocked=t.blocked,
                             wrist_support=t.hand,verified=False,review_required=True,
                             score=round(float(np.mean([p[2] for p in after])),4)))
        return rows


class Review:
    """One import. The worker creates a separate review event per product."""
    history_frames=MAX_FRAMES

    def __init__(self,zone,models=None,*,shelves_only=False):
        count=len(zone)//4-int(not shelves_only)
        self.tracker=Tracker({f"Shelf {i+1}":zone[4*i:4*i+4] for i in range(count)},
                             None if shelves_only else zone[-4:])
        self.models=models

    def step(self,raw,index):
        hands=[]
        if self.models:
            poses,_=self.models.observe(raw)
            hands=[(p[0]*vision.H/vision.W,p[1]) for pose in poses for p in pose[-1] if p is not None]
        self.tracker.step(raw,index,hands)

    def finish(self):
        tr=self.tracker
        result=[]
        for row in tr.finish():
            target=row["destination"]
            label=f"Possible placement in {target}." if target else "Destination unclear."
            reason=(f"Possible pickup {row['id']} from {row['source']} around {row['start']:.1f} s. "
                    f"{label} Check the product and its release before confirming.")
            result.append(dict(kind="item_track",reason=reason,features=None,
                               offset=tr.index/FPS,track=row))
        if not result and (gap:=shelf_evidence.checks([tr],[[]])[0]):
            result.append(dict(kind="shelf_check",reason=gap["reason"],features=None,offset=tr.index/FPS))
        return result
