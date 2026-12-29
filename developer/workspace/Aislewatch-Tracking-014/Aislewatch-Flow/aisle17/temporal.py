"""T17-1 single-camera overhead withdrawal proposals. No destinations or alerts."""
from math import hypot
from dataclasses import dataclass
from collections import deque
import cv2 as cv
import numpy as np
from edge.pilot_features import infer


def operating_metrics(truth, pred):
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    if len(truth) != len(pred) or truth.all() or not truth.any():
        raise ValueError("Incomplete measurement")
    tp, fn = int(pred[truth].sum()), int((~pred[truth]).sum())
    fp, tn = int(pred[~truth].sum()), int((~pred[~truth]).sum())
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=tp/(tp+fn), fpr=fp/(fp+tn),
                accuracy=(tp+tn)/len(truth), precision=tp/(tp+fp) if tp+fp else None)


def texture(img):
    p = cv.resize(img, (32,32), interpolation=cv.INTER_AREA)
    g = cv.cvtColor(p, cv.COLOR_BGR2GRAY)
    sat = cv.cvtColor(p, cv.COLOR_BGR2HSV)[:,:,1]
    gradient = cv.Canny(g, 48, 118)
    inner = np.s_[5:27, 5:27]
    return np.array([g.std(), sat.std(), gradient.mean()/255,
                     g[inner].std(), sat[inner].std(), gradient[inner].mean()/255,
                     (sat>145).mean(), (g>205).mean(), (g<62).mean(),
                     *p[inner].std((0,1)), np.abs(cv.Laplacian(g,cv.CV_32F)).mean()])


def features(before, after, stock):
    a = np.median(after, axis=0)
    b = np.median(before, axis=0) if before else np.zeros_like(a)
    return np.r_[a, b, a-b, float(bool(len(before))), stock]


@dataclass
class Tip:
    t: float
    x: int
    y: int
    d: float
    patch: np.ndarray


class Surface:
    """Top shelves calibrated as normalized rectangles. Neutral startup required."""
    def __init__(self, im, zones):
        self.h, self.w = im.shape[:2]
        self.size = max(12, round(.062*min(self.h, self.w)))
        self.lip = np.zeros(self.w, np.int32)
        for x,y,r,b in zones:
            if not 0 <= x < r <= 1 or not 0 <= y < b <= 1:
                raise ValueError("Invalid shelf")
            segment = self.lip[round(x*self.w):round(r*self.w)]
            np.maximum(segment, round(b*self.h), out=segment)
        if self.lip.max() <= 0:
            raise ValueError("Missing shelf")
        self.top = min(self.h, int(self.lip.max()+4*self.size))
        self.base = cv.GaussianBlur(im[:self.top], (7,7), 0)

    def tips(self, t, im):
        s = self.size
        diff = cv.absdiff(self.base, cv.GaussianBlur(im[:self.top], (7,7), 0))
        high = cv.max(cv.max(diff[:,:,0], diff[:,:,1]), diff[:,:,2])
        fg = np.uint8(high > np.clip(np.median(high[::8,::8])*1.8+26, 30, 70))
        fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((5,5),np.uint8))
        fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((9,9),np.uint8))
        _, mask, stats, _ = cv.connectedComponentsWithStats(fg)
        result = []
        # Separate multiple leading edges even when arms join lower in the image.
        for i, (x,y,w,h,n) in enumerate(stats[1:], 1):
            if n < .4*s*s or w < .22*s or h < .6*s:
                continue
            if not self.lip[x:x+w].max() or y+h < self.lip[x:x+w].max():
                continue
            region = mask[y:y+h, x:x+w] == i
            leading = np.argmax(region, axis=0).astype(np.float32)
            leading = cv.GaussianBlur(leading.reshape(1,-1),(11,1),0)[0]
            remaining = np.ones(w, bool)
            for _ in range(4):
                if not remaining.any():
                    break
                pos = int(np.argmin(np.where(remaining, leading, np.inf)))
                a = np.arange(w)-pos
                local = (np.abs(a) <= .65*s) & (leading <= leading[pos]+.33*s)
                near = np.flatnonzero(local)
                cx = int(np.median(near))
                remaining[np.abs(np.arange(w)-cx) <= 1.38*s] = False
                col, row = int(x+cx), int(y+leading[pos])
                if len(near) < .18*s or col < s//2 or col+s//2 >= self.w:
                    continue
                if min(leading[max(0,cx-s):cx+s]) < leading[pos]-.27*s:
                    continue
                lip = self.lip[col]
                if not lip or row > lip + 2.8*s or row+s > self.h:
                    continue
                p = im[row:row+s, col-s//2:col-s//2+s]
                result.append(Tip(t, col, row, float(row-lip)/s, texture(p)))
        return sorted(result, key=lambda a:a.y)[:12]


class Pulls:
    """Chronological contact, withdrawal and short post-contact look-ahead."""
    def __init__(self, surface):
        self.surface = surface
        self.active = []
        self.recent = deque(maxlen=18)
        self.candidates = []
        self.before = deque(maxlen=6)

    def _propose(self, path, im):
        s = self.surface.size
        if len(path) < 4 or path[-1].d < .36:
            return False
        contacts = [j for j,tip in enumerate(path) if tip.d < .27]
        if len(contacts) < 2:
            return False
        end = contacts[-1]
        outgoing = path[end+1:]
        if len(outgoing) < 2:
            return False
        deep = min(path[j].d for j in contacts)
        if max(y.d for y in outgoing)-deep < .68:
            return False
        contact = path[end]
        if contact.t-path[contacts[0]].t > 5.:
            return True
        if any(contact.t-p.t < 1.1 and abs(contact.x-p.x) < 2*s for p in self.recent):
            return True
        prior = [y.patch for y in path[:contacts[0]] if .27 <= y.d < 2.1][-4:]
        post = [y.patch for y in outgoing if y.d < 2.4][:4]
        if not post:
            return False
        left, right = max(0,contact.x-s), min(self.surface.w, contact.x+s)
        y = self.surface.lip[contact.x]
        region = np.s_[max(0,y-s):y,left:right]
        old = self.before[0][region]
        new = im[region]
        stock = float((cv.absdiff(old,new).max(2)>45).mean())
        feat = features(prior, post, stock)
        self.candidates.append((dict(seconds=contact.t, confirmed_at=path[-1].t,
                                      point=[contact.x/self.surface.w,contact.y/self.surface.h],
                                      depth=deep, prior_samples=len(prior), samples=len(post),
                                      stock=stock), feat))
        self.recent.append(contact)
        return True

    def step(self, t, im):
        s = self.surface.size
        tips = self.surface.tips(t, im)
        self.before.append(im[:self.surface.top].copy())
        options = []
        for i,path in enumerate(self.active):
            a = path[-1]
            if t-a.t > .31:
                continue
            for j,b in enumerate(tips):
                d = hypot(b.x-a.x,b.y-a.y)
                if d <= s*(1.25+9*(t-a.t)):
                    options.append((d, i, j))
        matched, taken = set(), set()
        for _,i,j in sorted(options):
            if i not in matched and j not in taken:
                matched.add(i)
                taken.add(j)
                self.active[i].append(tips[j])
                if self._propose(self.active[i], im):
                    self.active[i] = self.active[i][-2:]
        self.active = [p[-58:] for p in self.active if t-p[-1].t < .31]
        self.active.extend([b] for j,b in enumerate(tips) if j not in taken)

    def finalize(self, model):
        result = [row for row,_ in self.candidates]
        if result:
            x = np.array([v for _,v in self.candidates])
            for name in ("outgoing", "temporal"):
                scores = infer(model[name], x[:,model[name+"_columns"]])[:,1]
                for row, p in zip(result, scores):
                    row[name+"_score"] = float(p)
                    row[name] = float(p) >= float(model[name+"_cutoff"])
        return result
