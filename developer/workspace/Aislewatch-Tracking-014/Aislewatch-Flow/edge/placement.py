"""Suggest destinations for a short, fixed-view, untagged review.

A changed patch is not proof of a pickup. Multiple similar destinations suppress
the hint. This detector cannot append any verified item or payment evidence.
"""
import numpy as np
from . import markers, vision
from .interaction_ml import MIN_FRAMES, MAX_FRAMES

# Work at the same 160 x 90 YUV resolution as the shelf detector.
SAMPLES = 3
MAX_PATCHES = 8


def difference(a, b):
    return np.max(np.abs(a-b), axis=-1)


def stable(samples):
    """Limit candidates to regions with a consistent three-sample appearance."""
    median = np.median(samples, axis=0)
    return median, np.max(difference(samples,median), axis=0)<16


def _patches(before, still, during, quiet, shelves):
    import cv2
    changed = (difference(before,during)>30) & still & quiet
    for index,area in enumerate(shelves):
        rows, cols = area
        mask = changed[area].astype(np.uint8)
        # A pan, hand covering most of the shelf or a lighting jump is ambiguous.
        if mask.mean()>.55:
            continue
        _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
        for x,y,w,h,n in stats[1:]:
            if min(w,h)<5 or max(w,h)>48 or n<.45*w*h or n<32:
                continue
            y,x = int(y)+rows.start, int(x)+cols.start
            patch = before[y:y+h,x:x+w]
            if np.max(patch.std((0,1))) < 10:
                continue
            yield (index,x,y,int(w),int(h)), patch


def _matches(patch, start, middle, end, rest, area):
    """Look for a newly visible, stationary patch in any part of this zone."""
    import cv2
    h,w = patch.shape[:2]
    now = end[area]
    if now.shape[0]<h or now.shape[1]<w:
        return False
    # Subtract the constant YUV offset before template matching.
    distance = cv2.matchTemplate(now-128., patch-128., cv2.TM_SQDIFF)
    error = np.sqrt(np.maximum(distance,0)/(3*h*w))
    # Inspect at most the three closest positions, including the original slot.
    for _ in range(3):
        y,x = np.unravel_index(error.argmin(),error.shape)
        if error[y,x]>15:
            return False
        crop = np.s_[y:y+h,x:x+w]
        if rest[area][crop].mean()>.90:
            # A look-alike already there at both earlier times proves nothing.
            for reference in (start,middle):
                if (difference(reference[area][crop],patch)>30).mean()>.45:
                    return True
        error[max(0,y-h//2):y+h//2+1,max(0,x-w//2):x+w//2+1] = np.inf
    return False


def suggest(frames, areas):
    """Return a candidate source and destination zone(s), never a unit ID."""
    before, still = stable(frames[:SAMPLES])
    end, rest = stable(frames[-SAMPLES:])
    possible = set()
    sources = set()
    seen = set()
    for t in range(SAMPLES,len(frames)-SAMPLES+1,2):
        middle, quiet = stable(frames[t:t+SAMPLES])
        for key,patch in _patches(before,still,middle,quiet,areas[:-1]):
            if key in seen:
                continue
            sources.add(key[0])
            seen.add(key)
            if len(seen)>MAX_PATCHES:
                return sources, set()
            for j,area in enumerate(areas):
                if _matches(patch,before,middle,end,rest,area):
                    possible.add(j)
    return sources, possible


class Review:
    history_frames = MAX_FRAMES

    def __init__(self, zone):
        if not markers.valid_route(zone):
            raise vision.VisionError("Draw separate shelves and one fixed basket.")
        self.areas = [vision._zone(zone[i:i+4]) for i in range(0,len(zone),4)]
        self.frames = []

    def step(self, raw, index):
        if index >= MAX_FRAMES:
            raise vision.VisionError("Choose one clip of 4 to 24 seconds.")
        self.frames.append(vision._pixels(raw))

    def finish(self):
        if len(self.frames)<MIN_FRAMES:
            raise vision.VisionError("Show the shelf before, during and after the pickup.")
        src,dest = suggest(np.asarray(self.frames), self.areas)
        if not src:
            return None
        source = f"Shelf {next(iter(src))+1}" if len(src)==1 else "Several shelves"
        reason = f"{source} changed. "
        if len(src)==len(dest)==1:
            n = next(iter(dest))
            where = "the fixed basket" if n==len(self.areas)-1 else f"Shelf {n+1}"
            reason += f"A similar patch appeared in {where}. "
        else:
            reason += "Destination unclear. "
        return dict(kind="placement_hint", offset=(len(self.frames)-1)/vision.FPS,
                    features=None, reason=reason+"Check the entire clip before confirming a pickup or placement.")
