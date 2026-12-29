"""Absolute and recent appearance templates, supporting only observed positions."""
import cv2 as cv
import numpy as np
from flow28.motion import bounds
from gr28.tracks import summarize
ARMS=('initial','recent','blend')

def roi(im,b):
    x,y,u,v=b
    return im[y:v,x:u]

def locate(im,template,box,velocity):
    x,y,u,v=box
    w=u-x;h=v-y
    dx,dy=velocity
    radius=max(26,min(45,max(w,h)))
    l=max(0,x+dx-radius); top=max(0,y+dy-radius)
    area=im[top:min(200,v+dy+radius),l:min(320,u+dx+radius)]
    if h>area.shape[0] or w>area.shape[1]:return None,'border'
    cost=cv.matchTemplate(area,template,cv.TM_SQDIFF)
    best,_,(i,j),_=cv.minMaxLoc(cost)
    if best>3*w*h*21**2:return None,'appearance'
    # A near duplicate away from the chosen peak is not identity evidence.
    rx=max(3,w//2);ry=max(3,h//2)
    cost[max(j-ry,0):j+ry+1,max(i-rx,0):i+rx+1]=1e15
    rival=cv.minMaxLoc(cost)[0]
    if rival<=best*1.06+3*w*h*2**2:return None,'ambiguity'
    return [l+i,top+j,l+i+w,top+j+h],'observed'

def follow(frames,starts,indices):
    if not indices or indices[0]!=0 or indices[-1]!=len(frames)-1: raise ValueError('indices')
    cv.setNumThreads(1)
    lab=[cv.cvtColor(cv.GaussianBlur(im,(3,3),0),cv.COLOR_BGR2Lab) for im in frames]
    results={arm:[] for arm in ARMS}
    for s in starts:
        init=list(map(round,bounds(s[:2],s[2:4])))
        initial=roi(lab[0],init)
        if min(initial.shape[:2])<1:raise ValueError('empty window')
        for arm in ARMS:
            sequence=[]
            box=init; vel=[0,0]; current=initial
            reason='end'
            last=0
            for t,frame in enumerate(lab):
                if t:
                    template=initial if arm=='initial' else current if arm=='recent' else cv.addWeighted(initial,.5,current,.5,0.)
                    target,code=locate(frame,template,box,vel)
                    if target is None:
                        reason=code
                        break
                    vel=[round(.5*vel[i]+.5*(target[i]-box[i])) for i in (0,1)]
                    box=target; current=roi(frame,box)
                last=t
                if t in indices:
                    x,y,u,v=box
                    sequence.append((indices.index(t),((x+u)/2,(y+v)/2,u-x,v-y,*cv.mean(current)[:3],float(s[4]),box)))
            results[arm].append(dict(last=last,reason=reason,initial=init,
                track=summarize(sequence,len(indices)),observed=[d[8] for _,d in sequence]))
    return results
