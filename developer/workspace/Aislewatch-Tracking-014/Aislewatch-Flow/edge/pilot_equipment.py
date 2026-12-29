"""Opt-in moving receptacle tracking from a reviewed rim, local frames only.

A person calibrates an approved store basket or cart at the first sample. Only
the four immutable rim strips are kept. A crop prediction is audit evidence,
never authority to approve a bag or assign an item. No placement decision here.
"""
import math

import cv2
import numpy as np

from .pilot_features import KINDS, descriptor, infer, weights


class Equipment:
    """Fixed-size translation tracker. Recreate manually after any loss.

    Supply the outer rim rectangle in integer pixels on the letterboxed BGR
    frame. step() returns (interior_xywh, (dx,dy)) or None. Displacements are
    signed pixels since the previous sample, not a product speed or confidence.
    """
    def __init__(self,kind,box):
        if kind not in ("basket","cart"):
            raise ValueError("Select a store-approved basket or cart")
        if (not isinstance(box,(tuple,list)) or len(box)!=4 or
                any(type(v) is not int for v in box)):
            raise ValueError("Use integer outer rim xywh pixels")
        x,y,w,h=box
        if min(x,y)<0 or min(w,h)<24 or max(w,h)>480 or max(w,h)>5*min(w,h):
            raise ValueError("Choose a clearly visible, bounded rim")
        self.kind=kind
        self.box=tuple(box)
        self._rim=None
        self._shape=None
        self._pad=max(4,round(.15*min(w,h)))
        self.lost=False
        self.reason=None
        self.audit={"kind":kind,"frames":0,"manual_calibration":True,"verified":False}

    def _stop(self,reason):
        self.lost=True
        self.reason=reason
        self.audit["loss"]=reason
        self._rim=None
        return None

    def _init(self,frame):
        x,y,w,h=self.box
        p=self._pad
        im=frame[y:y+h,x:x+w]
        self._rim=[(0,0,im[:p].copy()),(0,h-p,im[h-p:].copy()),
                   (0,p,im[p:h-p,:p].copy()),(w-p,p,im[p:h-p,w-p:].copy())]
        # Distinct structure along both axes is required to resolve translations.
        spreads=[float(np.std(b,axis=(0,1)).mean()) for _,_,b in self._rim]
        if min(max(spreads[:2]),max(spreads[2:]))<10:
            return self._stop("Rim texture too low. Recalibrate on a visible rim.")
        net=weights()
        model=str(net["selected"])
        desc=descriptor(im)
        features=desc[:13] if model=="simple" else desc
        votes=infer(net[model],[features])[0]
        label=KINDS[int(votes.argmax())]
        self.audit.update(classifier=model,top_label=label,agrees=label==self.kind,
                          calibrated_class_score=round(float(votes[KINDS.index(self.kind)]),6))
        return True

    def _locate(self,frame):
        x,y,w,h=self.box
        height,width=frame.shape[:2]
        # Local search only. A distant copy is never a recovery candidate.
        radius=min(60,max(30,round(.8*min(w,h))))
        left,top=max(0,x-radius),max(0,y-radius)
        right,bottom=min(width-w,x+radius),min(height-h,y+radius)
        errors=[]
        for ox,oy,b in self._rim:
            a,d=b.shape[:2]
            region=frame[top+oy:bottom+oy+a,left+ox:right+ox+d]
            response=cv2.matchTemplate(region,b,cv2.TM_SQDIFF)
            errors.append(np.maximum(response,0)/b.size)
        # Compare immutable rim residuals, independently rejecting a blocked side.
        score=np.sqrt(np.mean(errors,axis=0))
        best,_,(u,v),_=cv2.minMaxLoc(score)
        worst=math.sqrt(max(float(r[v,u]) for r in errors))
        # Suppress only the immediately adjacent peak neighbourhood.
        eps=max(2,self._pad//3)
        score[max(0,v-eps):v+eps+1,max(0,u-eps):u+eps+1]=np.inf
        margin=float(score.min())-best
        self.audit.update(rim_rmse=round(best,5),worst_side_rmse=round(worst,5),
                          margin=round(margin,5) if math.isfinite(margin) else None)
        if best>15 or worst>23:
            return self._stop("Blocked or changed rim")
        if margin<6:
            return self._stop("Ambiguous rim matches")
        dx,dy=u+left-x,v+top-y
        if math.hypot(dx,dy)>min(36,.58*min(w,h)):
            return self._stop("Rim displacement exceeds supported motion")
        return dx,dy

    def step(self,frame):
        if self.lost:
            return None
        if (not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or
                frame.shape[2]!=3 or frame.shape[:2] not in ((180,320),(360,640),(540,960))):
            return self._stop("Unsupported letterboxed BGR preview")
        if self._shape is not None and frame.shape!=self._shape:
            return self._stop("Resolution changed")
        x,y,w,h=self.box
        if x+w>frame.shape[1] or y+h>frame.shape[0]:
            return self._stop("Rim outside preview")
        self.audit["frames"]+=1
        if self._rim is None:
            self._shape=frame.shape
            if not self._init(frame):
                return None
        shift=self._locate(frame)
        if shift is None:
            return None
        dx,dy=shift
        x+=dx
        y+=dy
        self.box=x,y,w,h
        p=self._pad
        return (x+p,y+p,w-2*p,h-2*p),(float(dx),float(dy))
