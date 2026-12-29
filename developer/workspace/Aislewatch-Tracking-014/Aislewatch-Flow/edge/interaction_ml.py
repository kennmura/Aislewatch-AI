"""Local, bounded short-clip review for the MNNIT laboratory framing.

This detector observes motion. It has no product ID, checkout evidence or
customer identity. Positive outputs enter the ordinary manual review queue.
"""
import hashlib
import json
from pathlib import Path
from threading import Event

import numpy as np
from . import vision

MODEL = Path(__file__).with_name("interaction-ml.json")
VERSION = "lab-motion-1"
MIN_FRAMES, MAX_FRAMES = 4 * vision.FPS, 24 * vision.FPS
# After aspect-preserving letterboxing, slice the lower interaction area.
BOX = (37, 24, 109, 90)
# Local regions on the pooled 12 by 11 motion field, in x0,x1,y0,y1 order.
REGIONS = ((1,7,3,8), (1,7,8,11), (1,7,0,3), (7,11,2,8),
           (4,8,5,9), (3,7,2,5), (1,4,3,7), (7,10,5,9),
           (5,9,8,11), (4,7,6,8), (2,6,4,7), (0,4,6,10))
LENGTHS = (144, 448, 168, 336, 256)


def motion(a, b):
    """One pair of 5 Hz YUV crops -> 14 channels, averaged in 6x6 tiles."""
    import cv2
    flow = cv2.calcOpticalFlowFarneback(np.uint8(a[:,:,0]), np.uint8(b[:,:,0]),
                                          None, .5, 3, 9, 3, 5, 1.2, 0)
    change = b - a
    change -= np.median(change[::4,::4], axis=(0,1))
    diff = np.clip((np.max(np.abs(change), 2) - 8.) / 30., 0, 1)
    color = np.clip((np.max(np.abs(change[:,:,1:]), 2) - 5.) / 22., 0, 1)
    u, v = flow.transpose(2,0,1)
    mag = np.sqrt(u*u + v*v)
    jumps = (np.abs(cv2.Sobel(flow, cv2.CV_32F, 1, 0, ksize=3))
             + np.abs(cv2.Sobel(flow, cv2.CV_32F, 0, 1, ksize=3)))
    dx, dy = (flow - cv2.blur(flow, (25,25))).transpose(2,0,1)
    channels = np.stack([
        np.clip((mag - .35)/2.8, 0, 1), diff, color, np.minimum(jumps.sum(2)/12., 1.),
        np.clip(np.hypot(dx,dy)/2., 0, 1), np.minimum(mag,7)/7.,
        *[np.clip(q/4, 0, 1) for q in (u,-u,v,-v)],
        *[np.clip(q/2, 0, 1) for q in (dx,-dx,dy,-dy)]])
    return channels.reshape(14,11,6,12,6).mean(axis=(2,4))


def statistics(a):
    return np.stack([a.mean(0), a.std(0), np.sort(a, axis=0)[-4:].mean(0),
                     np.sqrt(a).mean(0)]).ravel()


def describe(s):
    """Equal-weight feature families. No raw appearance, filename or duration."""
    if (s.ndim != 4 or s.shape[1:] != (14,11,12)
            or not MIN_FRAMES <= len(s)+1 <= MAX_FRAMES or not np.isfinite(s).all()):
        raise vision.VisionError("Use one 4 to 24 second clip in the lab framing.")
    z = np.stack([s[:,:,y0:y1,x0:x1].mean((2,3))
                  for x0,x1,y0,y1 in REGIONS], axis=1)
    w,leg,top,stock,belt,chest,back,table,low,hip,arm,thigh = z.transpose(1,0,2)
    stable = 1/(1+6*((leg*.6 + thigh*.4)[:,0] + top[:,0]))
    local = np.stack([belt,hip,back,low,stock,table,chest,arm], axis=1) * stable[:,None,None]
    avg = z.mean(0)
    body = (top + leg)/2
    relative = np.stack([w/(body+.08), belt/(body+.08), hip/(leg+.05),
                         arm/(leg+.05), chest/(leg+.05), table/(leg+.05)], axis=1)
    activity = np.concatenate([z[...,:6], z[...,6:7]+z[...,7:8], z[...,8:9]+z[...,9:10]], -1)
    center = activity[:,[0,4,5,6,7,9,10,11]]
    amount = .5*activity[...,0] + .5*activity[...,1]
    background = amount[:,[1,2]].mean(1) + .5*amount[:,3]
    gate = np.clip(1-background*1.5, 0, 1)**2
    # Movement immediately before activity at the counter. Do not wrap ends.
    counter = amount[:,[3,7]]
    following = np.stack([np.concatenate([counter[k:], np.zeros_like(counter[:k])])
                          for k in range(1,7)]).mean(0).mean(1)
    before = center * gate[:,None,None] * following[:,None,None]
    return (statistics(z[:,:,:3]), statistics(local),
            (avg/(.035+avg.mean(0))).ravel(), statistics(relative), statistics(before))


def load(path=MODEL):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    w = np.asarray(data["weights"], dtype=np.float64)
    b = float(data["bias"])
    if (data["version"] != VERSION or w.shape != (sum(LENGTHS),)
            or not np.isfinite(w).all() or not np.isfinite(b)):
        raise ValueError("Invalid motion classifier.")
    return w, b


def margin(blocks, model):
    w, b = model
    if tuple(x.shape for x in blocks) != tuple((n,) for n in LENGTHS):
        raise ValueError("Incorrect feature schema.")
    score = float(np.concatenate(blocks) @ w + b)
    if not np.isfinite(score):
        raise ValueError("Invalid motion measurement.")
    return score


POLICY = MODEL.with_name("lab-policy.json")
SHIFTS = ((0,0), (-1,0), (1,0), (0,-1), (0,1))


def views(tiles, shifts=SHIFTS):
    """Simulate small framing changes by shifting the pooled motion field."""
    x = np.asarray(tiles)
    if x.ndim != 4:
        raise vision.VisionError("Use one 4 to 24 second clip in the lab framing.")
    padded = np.pad(x, ((0,0),(0,0),(1,1),(1,1)), mode="edge")
    return [describe(padded[:,:,1+dy:12+dy,1+dx:13+dx]) for dx,dy in shifts]


def cutoff(path=POLICY, weights=MODEL):
    cfg = json.loads(Path(path).read_text(encoding="utf8"))
    value = float(cfg["threshold"])
    if (cfg["policy"] != "two-of-five-v1" or not np.isfinite(value)
            or cfg["model_sha256"] != hashlib.sha256(Path(weights).read_bytes()).hexdigest()):
        raise ValueError("The lab policy does not match the classifier.")
    return value


def decision(scores, threshold):
    if len(scores)!=5 or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Expected five finite view scores and a decision threshold.")
    return float(sorted(scores)[-2] - threshold)


class Review:
    """Score only at EOF. Keep one reduced crop and bounded motion statistics."""
    history_frames = MAX_FRAMES

    def __init__(self, model=None, *, original=False):
        self.original = original
        self.threshold = None if original else cutoff()
        self.model = load() if model is None else model
        self.previous = self.blocks = self.score = None
        self.tiles = []

    def step(self, raw, index):
        if index >= MAX_FRAMES:
            raise vision.VisionError("Use a lab clip no longer than 24 seconds.")
        x,y,right,bottom = BOX
        crop = vision._pixels(raw)[y:bottom,x:right].copy()
        if self.previous is not None:
            self.tiles.append(motion(self.previous, crop))
        self.previous = crop

    def features(self):
        if self.blocks is None:
            self.previous = None
            self.blocks = describe(np.asarray(self.tiles))
        return self.blocks

    def finish(self):
        if self.original:
            self.score = margin(self.features(), self.model)
        else:
            self.previous = None
            fields = views(self.tiles)
            self.blocks = fields[0]
            self.score = decision([margin(x, self.model) for x in fields], self.threshold)
        if self.score < 0:
            return None
        return dict(kind="interaction_ml", offset=len(self.tiles)/vision.FPS, features=None,
                    reason="Lab motion pattern. Review the full clip and confirm any pickup "
                           "and destination. The timestamp marks the end of analysis.")


def extract(path):
    """Training and batch evaluation use the same decoder and code as import."""
    sampler = Review(model=(), original=True)
    for i, raw in enumerate(vision._frames(str(path), False, Event())):
        sampler.step(raw, i)
    return sampler.features()


def main():
    import argparse
    p = argparse.ArgumentParser(description="Offline lab review for one short video, or check the installed runtime.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--video", type=Path)
    args = p.parse_args()
    detector = Review()
    if args.check:
        import cv2
        from . import markers
        if not markers.available():
            p.error("OpenCV ArUco support is missing.")
        # Test optical flow, all feature blocks and policy, without a camera.
        for i in range(MIN_FRAMES):
            detector.step(bytes([128])*vision.NBYTES, i)
        if detector.finish() is not None:
            p.error("Static-scene check failed.")
        print(f"Lab classifier and product marker reader ready. OpenCV {cv2.__version__}")
        return
    try:
        for i, raw in enumerate(vision._frames(str(args.video), False, Event())):
            detector.step(raw,i)
        event = detector.finish()
    except vision.VisionError as exc:
        p.error(str(exc))
    print(json.dumps(dict(review=bool(event), net_margin=round(detector.score,6),
                          placement="unverified", action="Check the original video.")))


if __name__=="__main__":
    main()
