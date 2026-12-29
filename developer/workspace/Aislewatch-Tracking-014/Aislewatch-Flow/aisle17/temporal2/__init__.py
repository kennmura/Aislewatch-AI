"""Space-time contact proposals at an independently calibrated shelf front."""
import cv2 as cv
import numpy as np

from ..temporal import Surface, features, texture
from edge.pilot_features import infer

# Uniform local sampling in fractions of the expected product size.
UNIT = 24


class Strip:
    """Analyze one short overhead recording with a clear startup frame."""
    def __init__(self, frame, zones):
        front = Surface(frame, zones)
        self.width = int(round(front.w*UNIT/front.size))
        if not 1 <= self.width <= 1152:
            raise ValueError("Invalid aspect ratio")
        horizontal = np.linspace(0,front.w-1,self.width)
        lip = front.lip[horizontal.round().astype(int)]
        self.valid = (lip > 0) & (lip < front.h-front.size)
        vertical = np.arange(-UNIT, UNIT*3)[:,None]
        self.mx = np.tile(horizontal.astype("f"), (len(vertical),1))
        self.my = (lip+vertical*front.size/UNIT).astype("f")
        self.base = self._strip(frame)
        self.images = []
        self.masks = []
        self.clock = []
        self.contacts = []
        self.hw = frame.shape

    def _strip(self, frame):
        return cv.remap(frame, self.mx, self.my, cv.INTER_LINEAR)

    def step(self,t,frame):
        if len(self.images) >= 1800 or frame.shape != self.hw:
            raise ValueError("Split long recordings or changed camera geometry")
        if self.clock and not 0 < t-self.clock[-1] <= .31:
            raise ValueError("Inconsistent camera clock")
        img = self._strip(frame)
        diff = cv.GaussianBlur(cv.absdiff(img,self.base), (5,5), 0)
        mask = np.uint8(diff.max(2) > np.clip(np.median(diff[::5,::5])*2+19, 30, 72))
        mask[:,~self.valid] = 0
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3,3),np.uint8))
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5,5),np.uint8))
        # A narrow crossing at the front and a connected reach toward the aisle.
        touch = (mask[UNIT:UNIT+6].mean(0) >= .5) & (mask[UNIT+5:UNIT+14].mean(0) >= .5)
        self.contacts.append(touch)
        self.clock.append(t)
        self.images.append(img)
        self.masks.append(mask)

    def _directed(self, i, x, step):
        samples = []
        centers = []
        for j in range(i+step,i+7*step,step):
            if not 0 <= j < len(self.clock):
                break
            mask = self.masks[j]
            lo, hi = max(0,x-UNIT), min(self.width,x+UNIT)
            patch = mask[UNIT:UNIT*3, lo:hi]
            rows = np.flatnonzero(patch.sum(axis=1) >= UNIT*.22)
            if not len(rows):
                continue
            top = int(rows[0])
            cols = np.nonzero(patch[top:top+UNIT//2])[1]
            if len(cols) < UNIT:
                continue
            x = int(lo+np.median(cols))
            if x < UNIT//2 or x+UNIT//2 >= self.width:
                break
            left = x-UNIT//2
            img = self.images[j][UNIT+top:2*UNIT+top, left:left+UNIT]
            samples.append(texture(img))
            centers.append((x,top,j))
        return samples, centers

    def propose(self, model):
        timeline = np.uint8(self.contacts)
        timeline = cv.morphologyEx(timeline,cv.MORPH_OPEN,np.ones((2,4),np.uint8),
                                    anchor=(1,0))
        timeline = cv.morphologyEx(timeline,cv.MORPH_CLOSE,np.ones((3,7),np.uint8))
        _, regions, stats, _ = cv.connectedComponentsWithStats(timeline)
        candidates, matrix = [], []
        for k,(x,start,w,n,area) in enumerate(stats[1:],1):
            start = int(start)
            last = int(start+n-1)
            if n < 2 or n > 60 or area < UNIT*.8 or w > 5*UNIT:
                continue
            def center(index):
                return int(np.median(np.flatnonzero(regions[index] == k)))
            incoming, prev = self._directed(start,center(start),-1)
            outgoing, after = self._directed(last,center(last),1)
            if not outgoing or all(top < UNIT//4 for _,top,_ in after):
                continue
            x = center(last)
            roi = np.s_[:UNIT,max(0,x-UNIT):x+UNIT]
            old, new = self.images[max(0,start-2)][roi],self.images[after[-1][2]][roi]
            stock = float((cv.absdiff(old,new).max(2)>45).mean())
            matrix.append(features(incoming[:4],outgoing[:4],stock))
            candidates.append(dict(seconds=self.clock[(start+last)//2], start=self.clock[start],
                                   last=self.clock[last], confirmed_at=self.clock[after[-1][2]],
                                   x=x/self.width, pre=len(prev), post=len(after), stock=stock))
        if matrix:
            x = np.asarray(matrix)
            for key in ("outgoing","temporal"):
                probability = infer(model[key], x[:,model[key+"_columns"]])[:,1]
                for c,p in zip(candidates, probability):
                    c[key+"_score"] = float(p)
                    c[key] = float(p) >= float(model[key+"_cutoff"])
        return candidates
