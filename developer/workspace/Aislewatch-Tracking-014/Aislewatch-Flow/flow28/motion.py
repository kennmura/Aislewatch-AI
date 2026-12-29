"""Bidirectional dense flow, fixed-size interior windows. Does not infer physical identity."""
import cv2 as cv
import numpy as np
from gr28.tracks import summarize,overlap,blobs
from gr28.edges import regions
GRID=np.stack(np.meshgrid(np.linspace(-.32,.32,5),np.linspace(-.32,.32,5)),axis=-1).reshape(1,-1,2)
BORDER=np.array([320,200])

def query(box,fill=1.0):
    b=np.array(box,float)
    if b.shape!=(4,) or not np.isfinite(b).all() or np.any(b[:2]<0) or np.any(b[2:]>BORDER) or np.any(b[2:]<=b[:2]):
        raise ValueError('bad window')
    return np.r_[(b[:2]+b[2:])/2,b[2:]-b[:2],fill]

def seeds(frame):
    unique=[]
    for item in blobs(frame)+regions(frame):
        if not any(overlap(item[8],old[8])>.78 for old in unique): unique.append(item)
    return [query(item[8],item[7]) for item in unique]

def take(image,points):
    return cv.remap(image,points.astype(np.float32),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)

def inside(points):
    return np.all((points>=0)&(points<BORDER),axis=2)

def bounds(center,wh):
    return np.r_[np.maximum(0,center-wh/2),np.minimum(BORDER,center+wh/2)].round(3).tolist()

def trace(frames,windows,checkpoints):
    if not windows:return []
    if checkpoints[0]!=0 or checkpoints[-1]!=len(frames)-1 or len(set(checkpoints))!=len(checkpoints):
        raise ValueError('sampling')
    cv.setNumThreads(1)
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setFinestScale(0)
    starts=np.array(windows)
    tracks=[[] for _ in windows]
    rows=[dict(last=0,reason='end') for _ in windows]
    positions=starts[:,:2].copy()
    ids=np.arange(len(windows))
    wh=starts[:,2:4]
    prev=None
    for t,image in enumerate(frames):
        grey=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        lab=cv.cvtColor(image,cv.COLOR_BGR2Lab)
        grid=positions[ids,None,:]+GRID*wh[ids,None,:]
        if prev is not None:
            fw=dis.calc(prev,grey,None)
            bw=dis.calc(grey,prev,None)
            motion=take(fw,grid)
            nextgrid=grid+motion
            residual=np.linalg.norm(motion+take(bw,nextgrid),axis=2)
            delta=np.linalg.norm((take(lab,nextgrid).astype('f')-old_colors[ids])*[.65,1,1],axis=2)
            support=inside(grid)&inside(nextgrid)&(residual<=1.5)&(delta<38.)
            moving=np.median(motion,axis=1)
            coherent=support&(np.linalg.norm(motion-moving[:,None,:],axis=2)<2.5)
            target=positions[ids]+moving
            valid=(coherent.sum(axis=1)>=12)&np.all((target>=0)&(target<BORDER),axis=1)
            for j in np.flatnonzero(~valid):
                rows[ids[j]].update(reason='support',remaining=int(coherent[j].sum()))
            ids=ids[valid]
            if not len(ids): break
            positions[ids]=target[valid]
            grid=positions[ids,None,:]+GRID*wh[ids,None,:]
        colors=take(lab,grid).astype('f')
        if prev is None: old_colors=colors.copy()
        else: old_colors[ids]=colors
        prev=grey
        for i in ids: rows[i]['last']=t
        if t not in checkpoints: continue
        tick=checkpoints.index(t)
        for i,col in zip(ids,colors.mean(1)):
            box=bounds(positions[i],wh[i])
            det=(*positions[i].tolist(),*wh[i].tolist(),*col.tolist(),float(starts[i,4]),box)
            tracks[i].append((tick,det))
    for row,path in zip(rows,tracks):
        row.update(initial=path[0][1][8],track=summarize(path,len(checkpoints)),
                   observed=[d[8] for _,d in path])
    return rows
