"""Local shelf interaction evidence for review when product tracking fails.

Compute cues in calibrated regions only. No appearance embedding, person
tracking, filenames or camera identifiers enter the model. All clocks are
relative. The exported model is an uncalibrated ranking, never an item match.
"""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np

MODEL = Path(__file__).with_name('shelf-evidence.json')
WINDOW = 11


def _delta(a, b):
    import cv2
    return cv2.absdiff(a, b).max(axis=2)


def _local(mask):
    import cv2
    return cv2.boxFilter(mask.astype('float32'), -1, (WINDOW, WINDOW),
                         borderType=cv2.BORDER_CONSTANT)


class Evidence:
    """Accumulate compact motion statistics, with a fixed frame buffer."""

    def __init__(self, shelves):
        self.shelves = shelves
        self.before = []
        self.history = []
        self.rows = []
        self.best = None

    def observe(self, frame, index):
        import cv2
        # Mild smoothing suppresses codec noise around lettering on packaging.
        image = cv2.GaussianBlur(frame, (3, 3), .75)
        if index < 3:
            self.before.append(image)
        if self.history:
            d = _delta(image, self.history[-1])
            long = _delta(image, self.history[max(0, len(self.history)-3)])
            changed = d > 24
            prior = self.history[-1]
            stable = _delta(prior, self.history[max(0,len(self.history)-2)]) < 16
            arriving = (d > 30) & stable
            base = _delta(image, self.before[0]) > 32
            local = np.stack([_local(m) for m in (changed, long > 28, arriving, base)])
            gradient = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detail = cv2.convertScaleAbs(cv2.Laplacian(gradient, cv2.CV_16S))
            peak = []
            for name,(x,y,w,h) in self.shelves.items():
                r = np.s_[y:y+h,x:x+w]
                sub = local[:,y:y+h,x:x+w]
                # Measure motion in the core to discount people passing the edge.
                pad = min(6,(min(w,h)-1)//3)
                inside = sub[0,pad:h-pad,pad:w-pad]
                values = [changed[r].mean(), (d[r]>55).mean(), arriving[r].mean(),
                          (long[r]>28).mean(), base[r].mean(), (detail[r]>24).mean(),
                          inside.max(), (inside>.30).mean(), (inside>.64).mean(),
                          *sub.max(axis=(1,2)), float((sub[2]>.35).mean())]
                peak.append(values)
                strength = float(values[6] + values[7] + values[11] + values[2])
                if self.best is None or strength > self.best[0]:
                    j,i = np.unravel_index(inside.argmax(), inside.shape)
                    bx,by = int(x+pad+i),int(y+pad+j)
                    self.best = strength, name, index, max(0,min(309,bx-5)), max(0,min(169,by-5))
            self.rows.append(np.max(peak,axis=0))
        self.history = self.history[-2:] + [image]

    def vector(self):
        if len(self.rows)<4:
            return None
        rows = np.asarray(self.rows)
        a,b,c = np.array_split(rows,3)
        ends = .5*(a.mean(0)+c.mean(0))
        motion = [rows.mean(0), rows.std(0), rows.max(0),
                  np.sort(rows,axis=0)[-3:].mean(0), b.mean(0)-ends,
                  b.max(0)-.5*(a.max(0)+c.max(0)), c.mean(0)-a.mean(0)]
        before,after = self.before,self.history
        stable = lambda t: (_delta(t[0],t[1])<18)&(_delta(t[2],t[1])<18)
        both = stable(before)&stable(after)
        diff = _delta(before[1],after[1])
        mask = (diff>28)&both
        weak,strong = _local(mask),_local((diff>50)&both)
        persistence = []
        for x,y,w,h in self.shelves.values():
            r = np.s_[y:y+h,x:x+w]
            persistence.append([both[r].mean(),mask[r].mean(),weak[r].max(),strong[r].max(),
                               (weak[r]>.25).mean(),(weak[r]>.52).mean()])
        return np.r_[np.concatenate(motion),np.max(persistence,axis=0)]

    def cue(self):
        _,name,index,x,y = self.best
        return dict(source=name, box=[x/320,y/180,11/320,11/180], verified=False,
                    seconds=index/5, cue="shelf_motion",
                    reason=f"Check {name} near {index/5:.1f} s. Shelf motion only. No product or destination confirmed.")


@lru_cache(maxsize=1)
def _model():
    return json.loads(MODEL.read_text(encoding="utf-8"))


def predict(vector, model):
    z = np.clip((np.asarray(vector)-model['mean'])/model['scale'],-4,4)
    return float(z @ model['weights'] + model['intercept'])


def select(vectors, strengths, model=None):
    """Single view or two synchronized cameras. Return at most one cue."""
    if (len(vectors) not in (1,2) or len(vectors)!=len(strengths)
            or any(v is None for v in vectors) or max(strengths)<.50):
        return None
    kind = "paired" if len(vectors)==2 else "single"
    head = (_model() if model is None else model)[kind]
    if predict(np.mean(vectors,axis=0),head)<head['threshold']:
        return None
    return int(np.argmax(strengths))


def audit_signals(tracker):
    """Parallel internal signals for offline ablations. Never create inbox events."""
    evidence = tracker.evidence
    vector = evidence.vector() if 10<=tracker.index+1<=50 and not tracker.interrupted else None
    return dict(persistent=bool(tracker.shelf_change()), motion=bool(vector is not None and
        select([vector],[evidence.best[0]]) is not None), interrupted=bool(tracker.interrupted))


def checks(trackers, tracks):
    """A weak cue cannot create a product, confirm placement or override a path."""
    if len(trackers)!=len(tracks):
        raise ValueError("A track list is required for each view.")
    blank = [None]*len(trackers)
    if any(tracks):
        return blank
    if (len(trackers) not in (1,2) or any(t.manual or t.interrupted or
            not 10<=t.index+1<=50 for t in trackers)):
        return [None if t.manual else t.shelf_change() for t in trackers]
    if len(trackers)==1 and (persistent:=trackers[0].shelf_change()):
        return [persistent]
    evidence = [t.evidence for t in trackers]
    view = select([e.vector() for e in evidence], [e.best[0] for e in evidence])
    if view is not None:
        blank[view] = evidence[view].cue()
    return blank
