"""Trace merchandise corners between automatic observations. No item labels or network."""
from pathlib import Path
from collections import defaultdict,deque
from threading import Event
import sys,time,platform
import numpy as np
import cv2 as cv
from aisle18 import measure
from aisle18.replay import RUNS,CASES,inputs,digest,write,load,memory,frames
from aisle19 import full
from aisle22 import exclusive as e

HOME=RUNS/'point28'
SEEDS=range(82400,82500)
KINDS=('ordinary','reversed','overlap','gap','missing','copies','close','turn')
ARMS=('native','ends')
MARGIN=5

def render(seed,kind):
    """Frame n-2 has no pixel role. n-1 to n uses three frame intervals."""
    rng=np.random.default_rng(seed)
    camera=rng.integers(10,40,(120,210),dtype=np.uint8)
    textures=[cv.GaussianBlur(rng.integers(45,250,(34,38),dtype=np.uint8),(3,3),.6) for i in range(2)]
    if kind=='copies':textures[1]=textures[0]
    if kind not in KINDS:raise ValueError('Bad kind')
    frameset=[]; seq=[]
    for n in range(-1,4):
        frame=camera.copy()
        x=35+n*2
        y=40+n
        other=140-n*2
        if kind=='overlap':other=x+12
        if kind=='close':other=x+36
        if kind=='turn':
            x=40+4*abs(n-1)
            other=145-4*abs(n-1)
        boxes=[]
        for i,left in enumerate((x,other)):
            if not (kind=='gap' and n==1 and i==0):
                frame[y:y+34,left:left+38]=textures[i]
            boxes.append([left/210,y/120,(left+38)/210,(y+34)/120])
        if kind=='reversed' and n==3:boxes.reverse()
        if kind=='missing' and n==0:boxes[0]=None
        if n>=0:frameset.append(frame)
        if n in (-1,0,3):seq.append(boxes)
    return seq,frameset


def vote(counts):
    a,b=counts[0]
    c,d=counts[1]
    if min(a,d)>=3 and b+c==0:return 1
    if min(b,c)>=3 and a+d==0:return -1
    return 0


def resolve(old,new):
    # Only independent positive observations corroborating motion can recover an unknown.
    if old['both']:return old['both']
    if old['visual']==0 and old['motion']==new:return new
    return 0


def inside(points,box):
    a,b,c,d=box
    return ((points[:,0]>=a+MARGIN)&(points[:,0]<c-MARGIN)&
            (points[:,1]>=b+MARGIN)&(points[:,1]<d-MARGIN))


def sample(image,boxes):
    points=[];owners=[]
    for i,(l,t,r,b) in enumerate(boxes):
        if min(r-l,b-t)<=2*MARGIN:continue
        q=cv.goodFeaturesToTrack(image[t:b,l:r],40,.02,3,blockSize=3)
        if q is None:continue
        q=q.reshape(-1,2)+np.array([l,t],np.float32)
        q=q[inside(q,boxes[i])]
        points.extend(q)
        owners.extend([i]*len(q))
    return np.array(points,np.float32).reshape(-1,2),np.asarray(owners)


def direct(images,src,dst):
    points,owner=sample(images[0],src)
    params=dict(winSize=(11,11),maxLevel=2,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,20,.01))
    for start,stop in zip(images,images[1:]):
        if len(points)<3:break
        track,forward,photo=cv.calcOpticalFlowPyrLK(start,stop,points,None,**params)
        if track is None:return [[0,0],[0,0]]
        finite=np.isfinite(track).all(1)
        track[~finite]=0
        back,reverse,back_photo=cv.calcOpticalFlowPyrLK(stop,start,track,None,**params)
        if back is None:return [[0,0],[0,0]]
        ok=(forward.ravel()==1)&(reverse.ravel()==1)&finite
        ok &= (np.linalg.norm(points-back,axis=1)<=1.)&(photo.ravel()<20)&(back_photo.ravel()<20)
        ok &= inside(track,(0,0,stop.shape[1],stop.shape[0]))
        points,owner=track[ok],owner[ok]
    if len(points)<3:return [[0,0],[0,0]]
    return [[int(np.count_nonzero((owner==i)&inside(points,b))) for b in dst] for i in (0,1)]


def pair(images,src,dst):
    f=direct(images,src,dst)
    b=direct(images[::-1],dst,src)
    def decision(f,b):
        a=vote(f)
        return a if a==vote(b) else 0
    return dict(forward=f,back=b,direction=decision(f,b),
                reverse=decision([r[::-1] for r in f],b[::-1]))


def audit(images,history,others=None):
    if len(images)!=4 or not all(v.ndim==2 and v.shape==images[0].shape and v.dtype==np.uint8 for v in images):
        raise ValueError('Four original grayscale observations required')
    shape=images[0].shape[::-1]
    selected=e.select(history,shape,others)
    def hold(reason):
        return dict(reason=reason,**{mode:dict(direction=0,reverse=0) for mode in ARMS})
    if not selected:return hold('missing or contested')
    _,boxes=selected
    src,dst=[[e.rect(b,shape) for b in row] for row in boxes[1:]]
    for frame,regions in [(images[0],src),(images[-1],dst)]:
        if any(min(r-l,b-t)<=2*MARGIN for l,t,r,b in regions):return hold('too small')
        crops=[cv.resize(frame[t:b,l:r],(24,24),interpolation=cv.INTER_AREA) for l,t,r,b in regions]
        if cv.norm(crops[0],crops[1],cv.NORM_INF)==0:return hold('identical')
    return dict(native=pair(images,src,dst),ends=pair(images[::3],src,dst))


def stamp():
    return dict(engine=digest(Path(__file__)),plan=digest(HOME/'PLAN.md'),baseline=e.stamp(),
                prior=digest(e.HERE/'pred/predictions.json'),versions=[platform.python_version(),np.__version__,cv.__version__],
                control_seeds=[SEEDS.start,SEEDS.stop],control_kinds=list(KINDS),
                tuning=False,commercial_release=False,staff=None,placement=None)


def run(media,out):
    cv.setNumThreads(1)
    start=time.perf_counter()
    frozen=stamp()
    out.mkdir(exist_ok=False)
    write(out/'plan.json',frozen)
    controls=[]
    for seed in SEEDS:
        for kind in KINDS:
            hist,imgs=render(seed,kind)
            controls.append(dict(seed=seed,kind=kind,**audit(imgs,hist)))
    write(out/'controls.json',controls)
    print('Fixture rows',len(controls),flush=True)
    for key,(end,_) in CASES.items():
        path,_=inputs(media,key)
        base=measure.verified(full.HERE/'native',key)
        if digest(path)!=base['source_sha256']:raise ValueError('Changed source')
        old=load(e.HERE/'pred'/(key+'.json'))
        shape=tuple(old['shape'])
        jobs,_=e.schedule(base['tracks'],shape)
        queries=defaultdict(list)
        for tick,ids,hist,chosen in jobs:
            queries[3*tick].append((tick,ids,hist,chosen))
        buf=deque(maxlen=4)
        count=0; rows=[]
        for t,im,period in frames(path,Event(),30,1800):
            if t>=end:break
            if abs(t-count/30)>1e-6 or abs(period-1/30)>1e-6 or im.shape[:2]!=shape[::-1]:
                raise ValueError('Timeline mismatch')
            if any(i in queries for i in range(count,count+4)):
                buf.append(cv.cvtColor(im,cv.COLOR_BGR2GRAY))
            if count in queries:
                if len(buf)!=4:raise ValueError('Native observations missing')
                for tick,ids,hist,chosen in queries[count]:
                    if chosen:
                        # Recheck the exclusive patches from the all-rival schedule.
                        scale,boxes=chosen
                        fresh=e.select(hist,shape)
                        if fresh is None:raise ValueError('Invalid candidate')
                        if scale==fresh[0]:
                            test=audit(list(buf),hist)
                        else:
                            # No less conservative fallback when more than two products are involved.
                            test=dict(reason='other competition',**{m:dict(direction=0,reverse=0) for m in ARMS})
                    else:
                        test=dict(reason='missing or contested',**{m:dict(direction=0,reverse=0) for m in ARMS})
                    rows.append(dict(tick=tick,products=list(ids),**test))
            count+=1
        if count!=end*30 or len(rows)!=len(jobs) or digest(path)!=base['source_sha256']:
            raise ValueError('Incomplete replay')
        write(out/(key+'.json'),dict(rows=rows,frames=count,source=digest(path)))
        print('Retired',key,count,len(rows),flush=True)
    if stamp()!=frozen:raise ValueError('Configuration changed')
    write(out/'receipt.json',dict(source={k:digest(out/(k+'.json')) for k in ['controls',*CASES,'plan']},
          seconds=time.perf_counter()-start,peak_bytes=memory(),commercial_release=False))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
