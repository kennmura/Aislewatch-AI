"""Report repeated dynamic intervals. No camera health verdict can be emitted."""
import cv2 as cv
import numpy as np
from .area import assess,rectangles,require
from .sweep import configured,divide

def search(tape,fps):
    n=max(5,(fps+1)//2)
    # 24 by 16 pixels, one uint8 plane for each frame. No full images kept.
    samples=np.asarray(tape,dtype=np.uint8)
    for begin in range(n,len(tape)-n+1,max(1,n//2)):
        block=samples[begin:begin+n]
        motion=np.mean(np.abs(np.diff(block.astype('int16'),axis=0)),axis=1)
        if int((motion>=1.).sum())<3: continue
        # Compare the entire half-second against all prior, non-overlapping windows.
        distances=cv.matchTemplate(samples[:begin],block,cv.TM_SQDIFF)
        best,_,(_,origin),_=cv.minMaxLoc(distances)
        if best<=block.size*4**2:
            return dict(first=origin,second=begin,length=n)
    return None

def inspect(samples,zones,fps,seconds):
    require(type(zones) is dict and 1<=len(zones)<=6)
    channels={name:[] for name in zones}
    gross=divide(zones)
    def record():
        rect=None
        for stamp,im in samples:
            yield stamp,im
            if rect is None: rect=rectangles(zones,im.shape[1],im.shape[0])
            for name,sl in rect.items():
                thumb=cv.resize(im[sl],(24,16),interpolation=cv.INTER_AREA)
                channels[name].append(cv.cvtColor(thumb,cv.COLOR_BGR2GRAY).reshape(-1))
    result=assess(record(),gross,fps,seconds)
    found={name:pair for name,v in channels.items() if (pair:=search(v,fps)) is not None}
    result.update(repeated=found,spatial_state=result['state'])
    if found: result['state']='possible_repeat'
    return result

def guided(samples,route,fps,seconds):
    return inspect(samples,configured(route),fps,seconds)
