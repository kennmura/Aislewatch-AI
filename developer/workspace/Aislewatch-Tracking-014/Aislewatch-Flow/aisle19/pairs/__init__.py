"""P19. Joint evidence for two distinct, weak shelf withdrawals. Offline only."""
from dataclasses import dataclass
from itertools import combinations, permutations
from math import hypot
import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Mark:
    x: float
    y: float
    hue: float  # OpenCV hue units, half degree
    mass: float

    def box(self, camera):
        s = camera.size
        w, h = round(.6*s), s
        x = min(camera.w-w, max(0, round(self.x-w*.5)))
        y = min(camera.h-h, max(0, round(self.y-h*.5)))
        return [x/camera.w, y/camera.h, (x+w)/camera.w, (y+h)/camera.h]


def difference(a, b):
    return abs((a.hue-b.hue+90) % 180 - 90)


def distance(a, b):
    return hypot(a.x-b.x, a.y-b.y)


def weak_pairs(proposals, camera):
    weak = [i for i, e in enumerate(proposals) if not e["temporal"]]
    for i, j in combinations(weak, 2):
        a, b = proposals[i], proposals[j]
        if (1 <= b["seconds"] - a["seconds"] <= 4.5
            and abs(a["x"]-b["x"])*(camera.w-1) <= 2.5*camera.size):
            yield i, j


def marks(image, base, camera):
    """Find compact bright labels next to distinctive chromatic foreground."""
    s = camera.size
    lo = max(0, int(camera.lip[camera.lip > 0].min()) - s)
    hi = min(camera.h, int(camera.lip.max()) + 4*s)
    p = image[lo:hi]
    diff = cv.GaussianBlur(cv.absdiff(p, base[lo:hi]), (5, 5), 0).max(2)
    active = diff > 32
    hsv = cv.cvtColor(p, cv.COLOR_BGR2HSV)
    strong = active & (hsv[:, :, 1] > 132) & (np.ptp(p, 2) > 45)
    bright = active & (cv.cvtColor(p, cv.COLOR_BGR2GRAY) > 188)
    mask = cv.morphologyEx(bright.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, centers = cv.connectedComponentsWithStats(mask)
    result = []
    for (_, _, w, h, count), (x, y) in zip(stats[1:], centers[1:]):
        lip = camera.lip[round(x)]
        if (not lip or y+lo < lip-.25*s or y+lo > lip+2.5*s
                or count < .02*s*s or max(w,h) > s):
            continue
        left, right = max(0, round(x-.35*s)), min(camera.w, round(x+.35*s))
        top, bottom = max(0, round(y-.5*s)), min(p.shape[0], round(y+.8*s))
        v, u = np.nonzero(strong[top:bottom, left:right])
        if len(v) < .04*s*s:
            continue
        u, v = u+left, v+top
        hue = hsv[v,u,0].astype(float)
        # Smooth circular histogram over 30 degree intervals, choose one body.
        bins = (np.floor(hue/15 + .5).astype(int) % 12)
        hist = np.bincount(bins, minlength=12)
        peak = (hist*2 + np.roll(hist, -1) + np.roll(hist, 1)).argmax()
        keep = np.abs((hue - peak*15 + 90) % 180 - 90) <= 15
        if keep.sum() < .04*s*s:
            continue
        z = np.mean(np.exp((1j*np.pi/90)*hue[keep]))
        tone = float((np.angle(z)*90/np.pi) % 180)
        # Weight print and coloured body equally to avoid fragmenting a package.
        cx = float(.5*(x+u[keep].mean()))
        cy = float(.5*(y+v[keep].mean())+lo)
        balance = float(min(int(count), int(keep.sum())) / (s*s))
        result.append(Mark(cx, cy, tone, balance))
    return sorted(result, key=lambda r: -r.mass)[:32]


def near(e, mark, camera):
    return abs(e["x"]*(camera.w-1)-mark.x)/camera.size


def source(e, ref, observations, camera):
    candidates = []
    for n, seen in observations.items():
        dt = abs(n/10-e["seconds"])
        if not -.2 <= n/10-e["seconds"] <= .6:
            continue
        for mark in seen:
            offset, hue = near(e, mark, camera), difference(ref, mark)
            if offset <= 1 and hue <= 15:
                candidates.append((mark.mass / (1+offset+dt+hue/15), n, mark))
    return max(candidates, key=lambda r:r[0], default=None)


def joint(a, b, observations, camera):
    """Require both arrivals plus a consistent co-presence over three samples."""
    candidates = {}
    for n, seen in observations.items():
        if not 0 <= n/10-b["seconds"] <= 1.5:
            continue
        for p, q in permutations(seen, 2):
            if not (.5*camera.size <= distance(p,q) <= 2.5*camera.size
                    and near(a,p,camera) <= 2.5 and near(b,q,camera) <= 2.5
                    and difference(p,q) >= 30):
                continue
            sa = source(a,p,observations,camera)
            sb = source(b,q,observations,camera)
            if sa is None or sb is None or difference(sa[2],sb[2]) < 30:
                continue
            score = (p.mass*q.mass*sa[0]*sb[0]) / (1+near(a,p,camera)+near(b,q,camera))
            candidates.setdefault(n, []).append((score, n, (p,q), (sa,sb)))
    valid = []
    for n, rows in candidates.items():
        for row in rows:
            if all(any(all(distance(p,q) <= .6*camera.size and difference(p,q) <= 15
                           for p,q in zip(row[2], other[2]))
                       for other in candidates.get(k, ())) for k in (n-1,n+1)):
                valid.append(row)
    return max(valid, key=lambda r:r[0], default=None)
