"""Secondary slow-release diagnostic. Does not override the original placement record.

On a fixed shelf, a quick withdrawal at 30 Hz may change only a few pixels
per frame. Accumulate relative motion outside the box over a longer interval.
Never used to qualify automated store alerts. Supports fixed zones only.
"""
from collections import deque
import numpy as np
import cv2 as cv
from aisle16.follow import pixel,dist,crop,withdrawal,xyxy
from aisle16.pairs import desc,pair,predict
from aisle16.placement16 import Placement
from edge.pilot import frames
from threading import Event
class Audit:
    def __init__(self,track,zones):
        self.track=track
        self.zones=zones
        self.q=deque(maxlen=32)
        self.p=Placement(track['item_id'],zones)
        self.item=None
        self.taken=False
        self.stopped=False
        self.p.REST_TIME=.70
    def update(self,row,frame):
        t=row[0]
        if self.stopped:return
        if row[1] is None or row[5]<.5:
            self.stopped=True
            return
        b=pixel(row[1:5],frame)
        if self.item is None:
            self.item=desc(crop(frame,b))
            self.origin=b
        s=(b[2]*b[3])**.5
        if dist(self.origin,b)>1.25*s:self.taken=True
        # Keep only a small crop around the item, even in a long video.
        x,y,w,h=b
        u=max(0,x-w*2)
        v=max(0,y-h*2)
        self.q.append((t,b,u,v,frame[v:y+h*3,u:x+w*3].copy()))
        old=next((a for a in reversed(self.q) if t-a[0]>=.23),None)
        release=False
        contact=None
        if old and self.taken and t-old[0]<=.4 and dist(b,old[1])<s*.35:
            _,_,l,r,earlier=old
            patch=frame[r:r+earlier.shape[0],l:l+earlier.shape[1]]
            rel=(x-l,y-r,w,h)
            if min(rel[:2])>=0 and x-l+w<=patch.shape[1] and y-r+h<=patch.shape[0]:
                ring=withdrawal(earlier,patch,rel)
                _,previous_box,offset_x,offset_y,prior=self.q[-2]
                now=frame[offset_y:offset_y+prior.shape[0],offset_x:offset_x+prior.shape[1]]
                adj=withdrawal(prior,now,(x-offset_x,y-offset_y,w,h)) if dist(b,previous_box)<s*.2 else 1.
                if ring>.25 and adj<.15:
                    link=float(predict([pair(self.item,desc(crop(frame,b)))])[0])
                    if link>=.60:
                        release=True
                        contact=False
        if self.q and len(self.q)>1 and dist(self.q[-2][1],b)>.2*s:contact=True
        self.p.update(t,self.track['item_id'],row[1:5],float(row[5]),hand=contact,release=release)
    def result(self):
        o=self.p.result()
        if o['kind']!='unresolved':o['reason']='Apparent separation and rest in a fixed zone. Check the product and hand visually.'
        return o

def audit(path,tracks,zones,rate=30):
    selected=[a for a in tracks if a.get('assisted') and a.get('pickup')]
    if not selected:return []
    units=[Audit(a,zones) for a in selected]
    idx=[0]*len(units)
    for t,im,_ in frames(path,Event(),rate,1800):
        if max(im.shape[:2])>960:
            s=960/max(im.shape[:2])
            im=cv.resize(im,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
        for i,tr in enumerate(selected):
            if idx[i]>=len(tr['points']):continue
            row=tr['points'][idx[i]]
            if t<row[0]-.001:continue
            if abs(t-row[0])>.001:raise ValueError('Mismatched video clock')
            units[i].update(row,im)
            idx[i]+=1
        if all(n==len(k['points']) for n,k in zip(idx,selected)):break
    if any(n!=len(k['points']) for n,k in zip(idx,selected)):raise ValueError('Incomplete trajectory')
    return [u.result() for u in units]
