"""Optional local pose inference. State is per stream, temporary and geometric.

No identity, embeddings, demographic attributes or face landmarks are used.
Wrist-to-torso motion is a neutral observation, common in ordinary shopping.
"""
from dataclasses import dataclass, field
from math import dist, isfinite
from pathlib import Path

import numpy as np


@dataclass
class Arm:
    hits: int = 0
    since: int = 0
    first: tuple | None = None
    near: int = 0

    def observe(self, point, torso, size, zone, tick, fps):
        if point is None or tick - self.since > 2.4*fps:
            self.hits, self.near, self.first = 0, 0, None
        if point is None:
            return False
        x, y, w, h = zone
        inside = x <= point[0] <= x+w and y <= point[1] <= y+h
        distance = dist(point, torso)/size
        if inside and distance > .82:
            if self.hits == 0:
                self.first = point
                self.since = tick
            self.hits += 1
            self.near = 0
            return False
        if self.hits < 2:
            self.hits = 0
            return False
        if not inside and distance < .62 and dist(point, self.first)/size > .50:
            self.near += 1
            if self.near >= 2:
                self.hits, self.near, self.first = 0, 0, None
                return True
        else:
            self.near = 0
        return False


@dataclass
class Track:
    center: tuple
    scale: float
    arms: tuple = field(default_factory=lambda: (Arm(), Arm()))


def _point(keypoints, i, aspect):
    p = keypoints[i]
    if not (0 <= p.x <= 1 and 0 <= p.y <= 1):
        return None
    confidence = (p.visibility, getattr(p, "presence", None))
    if confidence[0] is None or any(c is not None and (not isfinite(c) or c < .65)
                                    for c in confidence):
        return None
    return (float(p.x)*aspect, float(p.y))


def _midpoint(a, b):
    return ((a[0]+b[0])/2, (a[1]+b[1])/2)


class PoseTracker:
    """Associate consecutive torso centers conservatively. Drop ambiguous matches."""

    def __init__(self, zone, fps, aspect):
        x, y, w, h = zone
        self.zone = (x*aspect, y, w*aspect, h)
        self.aspect = aspect
        self.fps = fps
        self.last = []

    def step(self, poses, tick):
        observed = []
        for points in poses:
            if len(points) < 25:
                continue
            shoulders_and_hips = [_point(points, i, self.aspect) for i in (11, 12, 23, 24)]
            if None in shoulders_and_hips:
                continue
            shoulders = _midpoint(*shoulders_and_hips[:2])
            hips = _midpoint(*shoulders_and_hips[2:])
            center = _midpoint(shoulders, hips)
            size = dist(shoulders, hips)
            if size < .11:
                continue
            wrists = [_point(points, i, self.aspect) for i in (15, 16)]
            observed.append((center, size, wrists))
        # Never carry gesture state through a missing frame, a track crossing,
        # a large jump or a many-to-one association.
        candidates = [[i for i, track in enumerate(self.last)
                       if .72 < size/track.scale < 1.39
                       and dist(track.center, center) < .46*min(size, track.scale)]
                      for center, size, wrists in observed]
        current = []
        hit = False
        for (center, size, wrists), ids in zip(observed, candidates):
            if len(ids) == 1 and sum(ids[0] in group for group in candidates) == 1:
                track = self.last[ids[0]]
                track.center, track.scale = center, size
            else:
                track = Track(center, size)
            for arm, point in zip(track.arms, wrists):
                if arm.observe(point, center, size, self.zone, tick, self.fps):
                    hit = True
            current.append(track)
        self.last = current
        return hit


class LocalPose:
    """Use one local MediaPipe VIDEO context per camera session."""

    def __init__(self, model_path, zone, fps, aspect):
        from .vision import VisionError
        try:
            model = Path(model_path).expanduser()
            if not model.is_file() or model.suffix.lower() != ".task":
                raise ValueError()
            import mediapipe as mp
            vision = mp.tasks.vision
            options = vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model.resolve())),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=3, min_pose_detection_confidence=.65,
                min_pose_presence_confidence=.65, min_tracking_confidence=.65)
            self.graph = vision.PoseLandmarker.create_from_options(options)
            self.mp = mp
            self.tracker = PoseTracker(zone, fps, aspect)
            self.fps = fps
        except Exception:
            raise VisionError("Check MediaPipe and the configured local pose model.") from None

    def observe(self, rgb, index):
        from .vision import VisionError
        try:
            frame = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                  data=np.array(rgb, dtype=np.uint8, order="C"))
            result = self.graph.detect_for_video(frame, round(index*1000/self.fps))
            return self.tracker.step(result.pose_landmarks, index)
        except Exception:
            raise VisionError("Local pose processing failed.") from None

    def close(self):
        self.graph.close()


def _check():
    """Run a local graph startup check before enabling the adapter in a store."""
    import argparse
    from .vision import VisionError
    parser = argparse.ArgumentParser(description="Check a local MediaPipe pose bundle.")
    parser.add_argument("model", help="Local path to a trusted .task file")
    args = parser.parse_args()
    try:
        estimator = LocalPose(args.model, [0, 0, .25, 1], 5, 16/9)
        try:
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            for tick in range(3):
                estimator.observe(blank, tick)
            print("Pose runtime opened the bundle and processed three blank test frames.")
        finally:
            estimator.close()
    except VisionError as error:
        parser.exit(status=1, message=f"{error}\n")


if __name__ == "__main__":
    _check()
