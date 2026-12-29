"""Track a printed product-unit marker across a calibrated rectangle.

Only the visible marker ID and its center enter the crossing state machine.
A lost, ambiguous or briefly visible marker cannot establish a transfer.
"""
from collections import Counter
from dataclasses import dataclass
from math import dist, isfinite
from pathlib import Path

import numpy as np
from PIL import Image

from .vision import FPS, W, H, NBYTES, VisionError

MODES = ("tag_shelf", "tag_basket", "tag_checkout", "tag_exit", "tag_route")
MAX_SHELVES = 5
ENTER = {
    "tag_shelf": ("item_returned", "entered the shelf area"),
    "tag_basket": ("basket_transfer", "entered the designated basket area"),
    "tag_checkout": ("checkout_seen", "entered the checkout area"),
    "tag_exit": ("exit_crossing", "entered the outward exit area"),
}
LEAVE_SHELF = ("item_removed", "moved out of the shelf area")
DWELL = 3
DEAD_BAND = 4  # pixels on each side of a zone boundary
MAX_GAP = FPS
MIN_EDGE = 24  # four pixels per cell, including the marker border
REST_PX = MIN_EDGE / 2  # guard against brief passes over a fixed shelf or basket


def valid_zone(zone):
    """The tag must have room to move both inside and outside the rectangle."""
    try:
        x,y,w,h = (float(v) for v in zone)
        return (all(isfinite(v) for v in (x,y,w,h)) and min(x,y) >= 0
                and min(w,h) >= .05 and x+w <= 1.000001 and y+h <= 1.000001
                and max(x*W, (1-x-w)*W, y*H, (1-y-h)*H) >= MIN_EDGE)
    except (TypeError, ValueError, OverflowError):
        return False


def valid_route(zone):
    """One to five shelves, then a basket. No shared interior pixels by design."""
    if not isinstance(zone, (list,tuple)) or len(zone) not in range(8, 4*(MAX_SHELVES+1)+1, 4):
        return False
    rects = [zone[i:i+4] for i in range(0,len(zone),4)]
    if not all(valid_zone(r) for r in rects):
        return False
    prior = []
    for rect in rects:
        x,y,w,h = map(float,rect)
        for a,b,c,d in prior:
            if (min(x+w,a+c) - max(x,a) > 1e-9 and
                    min(y+h,b+d) - max(y,b) > 1e-9):
                return False
        prior.append((x,y,w,h))
    return True


def _engine():
    try:
        import cv2
        aruco = cv2.aruco
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
        options = aruco.DetectorParameters()
        options.errorCorrectionRate = 0.0
        return aruco, dictionary, aruco.ArucoDetector(dictionary, options)
    except (ImportError, OSError, AttributeError, TypeError, RuntimeError):
        raise VisionError("Install OpenCV with ArUco support for tagged cameras.") from None


def available():
    try:
        _engine()
        return True
    except VisionError:
        return False


@dataclass
class _Unit:
    previous: tuple | None = None
    stable: bool | None = None
    uncertain: int = 0
    candidate: bool | None = None
    hits: int = 0

    anchor: tuple | None = None

    def observe(self, point, side, index, require_rest=False):
        if self.previous is not None and dist(point,self.previous) > .30:
            self.stable = self.candidate = None
            self.hits = 0
        self.previous = point
        if side is None:
            self.uncertain += 1
            if self.uncertain > MAX_GAP:
                self.stable = None
            self.candidate = None
            self.hits = 0
            return False
        # A visible unit may travel along a long shelf before coming to rest.
        # Only ambiguous boundary samples consume the uncertainty allowance.
        self.uncertain = 0
        resting = require_rest and side and self.stable is not True
        if (self.candidate is not side or (resting and self.anchor is not None and
                dist((point[0]*W, point[1]*H), self.anchor) > REST_PX)):
            self.candidate = side
            self.anchor = (point[0]*W, point[1]*H)
            self.hits = 0
        self.hits = min(self.hits+1, DWELL)
        if self.hits < DWELL:
            return False
        crossed = self.stable is not None and self.stable is not side
        self.stable = side
        return crossed


class Crossings:
    """Per-view state. Input points are (tag_id, normalized x, normalized y)."""
    def __init__(self, mode, zone):
        if mode not in ENTER or not valid_zone(zone):
            raise VisionError("Choose a product marker mode and a smaller zone with room on both sides.")
        self.mode = mode
        x,y,w,h = map(float, zone)
        self.bounds = (x, y, x+w, y+h)
        self.units = {}
        self.last = -1

    def side(self, x, y):
        left,top,right,bottom = self.bounds
        margin = min((x-left)*W, (right-x)*W, (y-top)*H, (bottom-y)*H)
        return None if abs(margin) <= DEAD_BAND else margin > 0

    def matches(self, points, index):
        if index != self.last+1:
            self.units.clear()
        self.last = index
        counts = Counter(tag for tag, _, _ in points)
        next_units = {}
        matches = []
        for tag, x, y in points:
            if not (type(tag) is int and 0 <= tag < 100 and counts[tag] == 1
                    and 0 <= x <= 1 and 0 <= y <= 1):
                continue
            unit = self.units.get(tag) or _Unit()
            next_units[tag] = unit
            inside = self.side(x,y)
            if not unit.observe((x,y), inside, index, self.mode in ("tag_shelf","tag_basket")):
                continue
            if inside or self.mode == "tag_shelf":
                kind, movement = ENTER[self.mode] if inside else LEAVE_SHELF
                matches.append(dict(tag_id=tag, kind=kind, features=None,
                                    offset=(index-DWELL+1)/FPS,
                                    reason=f"Marker {tag} {movement}. Verify the item and context."))
        # Disappearance or duplicate ID drops the entire observation history.
        self.units = next_units
        return matches

    def step(self, points, index):
        matches = self.matches(points, index)
        # This detector has a single observation slot per sample. Abstain
        # when two distinct products would compete for the same observation.
        return matches[0] if len(matches) == 1 else None

    def finish(self):
        self.units.clear()
        return None


class Route:
    """One camera, one marker decode per frame, independent shelf and basket boundaries."""
    def __init__(self, zone):
        if not valid_route(zone):
            raise VisionError("Draw separate shelves and a fixed basket without overlap.")
        self.areas = [Crossings("tag_shelf",zone[i:i+4]) for i in range(0,len(zone)-4,4)]
        self.areas.append(Crossings("tag_basket",zone[-4:]))
        self.pending = None

    def step(self, points, index):
        prior, self.pending = self.pending, None
        matches = []
        for n, area in enumerate(self.areas, 1):
            for event in area.matches(points, index):
                if area.mode == "tag_shelf":
                    event["reason"] = f"Shelf {n}. " + event["reason"]
                matches.append(event)
        # The video writer supports one event per frame. When a direct transfer
        # crosses both boundaries together, publish pickup first, destination next.
        # Competing units are ambiguous. Do not clear any pickup on their behalf.
        if len(matches) == 1:
            if prior is None:
                return matches[0]
            self.pending = matches[0]
        elif (prior is None and len(matches) == 2 and matches[0]["tag_id"] == matches[1]["tag_id"]
              and sum(m["kind"] == "item_removed" for m in matches) == 1):
            pickup, self.pending = sorted(matches, key=lambda m:m["kind"] != "item_removed")
            return pickup
        return prior

    def finish(self):
        for area in self.areas:
            area.finish()
        prior, self.pending = self.pending, None
        return prior


class Markers:
    def __init__(self, mode, zone):
        self.tracker = Route(zone) if mode == "tag_route" else Crossings(mode, zone)
        _, _, self.detector = _engine()

    def positions(self, raw):
        if len(raw) != NBYTES:
            raise VisionError("Incomplete frame for product marker detection.")
        gray = np.frombuffer(raw, dtype=np.uint8, count=W*H).reshape(H,W)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return []
        keys = [int(v) for v in ids.ravel()]
        counts = Counter(keys)
        points = []
        for tag, quad in zip(keys, corners):
            if counts[tag] != 1:
                continue
            xy = np.asarray(quad).reshape(4,2)
            if (not np.isfinite(xy).all() or np.any(xy < 2)
                    or np.any(xy >= (W-2,H-2))):
                continue
            edges = np.linalg.norm(xy - np.roll(xy,1,axis=0),axis=1)
            if min(edges) < MIN_EDGE or max(edges) > 2.25*min(edges):
                continue
            center = xy.mean(axis=0)
            points.append((tag, float(center[0])/W, float(center[1])/H))
        return points

    def step(self, raw, index):
        return self.tracker.step(self.positions(raw),index)

    def finish(self):
        # The end of a recording is never proof that a tag left the scene.
        return self.tracker.finish()


def print_marker(tag, path):
    """Write one square, lossless PNG with an integral white quiet margin."""
    if type(tag) is not int or not 0 <= tag < 100:
        raise ValueError("Use an integer marker ID from 0 to 99.")
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("Choose a new PNG filename.")
    aruco, dictionary, _ = _engine()
    code = aruco.generateImageMarker(dictionary, tag, 600)
    image = Image.fromarray(np.pad(code, 100, constant_values=255))
    with path.open("xb") as dest:
        image.save(dest, format="PNG")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate one printed product marker with a white border.")
    parser.add_argument("tag", type=int, help="Unique unit number from 0 to 99")
    parser.add_argument("output", type=Path, help="New PNG file")
    args = parser.parse_args()
    try:
        print_marker(args.tag, args.output)
    except (OSError, ValueError, VisionError) as exc:
        parser.error(str(exc))
    print(f"Marker {args.tag} saved to {args.output}. Keep the entire white margin.")
