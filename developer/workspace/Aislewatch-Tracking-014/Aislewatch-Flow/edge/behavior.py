"""Local geometric cues. No faces, embeddings or persistent person IDs."""
from dataclasses import dataclass, field
import math
import os
from pathlib import Path

import numpy as np
from . import vision as v
from .sequence import Sequence
from . import continuity

MODES = ("standard","sequence","wrist_path","wrist_fit","shelf_ml","interaction_ml","temporal_ml","ensemble_ml","item_tracks","item_shelves","placement_hint","interaction","checkout","exit","tag_shelf","tag_basket","tag_checkout","tag_exit","tag_route")
R = v.W / v.H
BAGS = {"backpack", "handbag", "suitcase"}


def inside(p, box):
    x,y,w,h=box
    return x<=p[0]<=x+w and y<=p[1]<=y+h


def folder():
    return Path(os.getenv("AISLEWATCH_FLOW_MODELS") or Path.home()/".aislewatch-models")


def available():
    from importlib.util import find_spec
    pose = bool(find_spec("mediapipe") and (folder()/"pose.task").is_file() and (folder()/"objects.tflite").is_file())
    tags = bool(find_spec("cv2"))
    return {"pose":pose, "bags":pose, "tags":tags,
            "ensemble_ml":tags and Path(__file__).with_name("lab-ensemble.json").is_file(),
            "temporal_ml":tags and Path(__file__).with_name("temporal-model.json").is_file(),
            "interaction_ml":tags and all(Path(__file__).with_name(f).is_file() for f in ("interaction-ml.json","lab-policy.json")),
            "shelf_ml":(folder()/"shelf-ml.json").is_file(),
            "wrist_fit":bool(pose and (folder()/"wrist-fit.json").is_file())}


class Models:
    """Stateless images allow reuse across offline evaluations with separate trackers."""
    def __init__(self, root=None):
        import mediapipe as mp
        root=Path(root or folder())
        from .setup_models import verify
        verify(root)
        self.mp=mp
        api=mp.tasks.vision
        base=mp.tasks.BaseOptions
        self.pose=api.PoseLandmarker.create_from_options(api.PoseLandmarkerOptions(
            base_options=base(model_asset_path=str(root/"pose.task")), num_poses=3,
            min_pose_detection_confidence=.45, min_pose_presence_confidence=.50))
        self.objects=None
        if (root/"objects.tflite").is_file():
            self.objects=api.ObjectDetector.create_from_options(api.ObjectDetectorOptions(
                base_options=base(model_asset_path=str(root/"objects.tflite")),score_threshold=.40,
                max_results=12,category_allowlist=sorted(BAGS)))

    def observe(self, raw):
        image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                data=np.array(v._rgb(raw), dtype=np.uint8, order="C"))
        poses=[]
        for points in self.pose.detect(image).pose_landmarks:
            def point(i):
                p=points[i]
                if min(p.visibility or 0,p.presence or 0)<.5 or not (0<=p.x<=1 and 0<=p.y<=1):
                    return None
                return p.x*R, p.y
            shoulders=[point(i) for i in (11,12)]
            hips=[point(i) for i in (23,24)]
            if None in shoulders+hips:
                continue
            def mid(a,b):
                return ((a[0]+b[0])/2,(a[1]+b[1])/2)
            top,base=mid(*shoulders),mid(*hips)
            size=max(math.dist(top,base),.8*math.dist(*shoulders))
            if size < .068:
                continue
            poses.append((mid(top,base),size,base,(point(15),point(16))))
        bags=[]
        if self.objects and poses:
            for obj in self.objects.detect(image).detections:
                b=obj.bounding_box
                if obj.categories[0].category_name in BAGS:
                    bags.append(tuple(x/v.H for x in (b.origin_x,b.origin_y,b.width,b.height)))
        return poses,bags

    def close(self):
        self.pose.close()
        if self.objects:
            self.objects.close()


@dataclass
class Track:
    center: tuple
    size: float
    arms: list=field(default_factory=lambda:[{},{}])
    outside: int=0
    inside: int=0


class Geometry:
    """Consecutive, unique torso associations only. No cross-camera person matching."""
    def __init__(self, mode, zone):
        self.mode=mode
        self.zone=(zone[0]*R,zone[1],zone[2]*R,zone[3])
        self.full=tuple(zone)==(0,0,1,1)
        self.last=[]

    def classify(self, poses, bags, tick):
        candidates=[[t for t in self.last if .6<size/t.size<1.65
            and math.dist(c,t.center) < .68*min(t.size,size)] for c,size,_,_ in poses]
        current=[]
        result=None
        for (center,size,hip,wrists),choices in zip(poses,candidates):
            t=choices[0] if len(choices)==1 and sum(any(x is choices[0] for x in a) for a in candidates)==1 else Track(center,size)
            t.center,t.size=center,size
            current.append(t)
            if self.mode in ("checkout","exit"):
                if inside(hip,self.zone):
                    t.inside+=1
                    if t.outside>=2 and t.inside==2:
                        result="exit_crossing" if self.mode=="exit" else "checkout_seen"
                else:
                    t.outside=1 if t.inside else t.outside+1
                    t.inside=0
                continue
            for wrist,state in zip(wrists,t.arms):
                if not wrist or tick-state.get("start",tick)>int(2.6*v.FPS):
                    state.clear()
                if not wrist:
                    continue
                far=math.dist(wrist,center)/size
                in_shelf=inside(wrist,self.zone)
                if in_shelf and far>1.02:
                    state.setdefault("start",tick)
                    state.setdefault("first",wrist)
                    state["hits"]=state.get("hits",0)+1
                    state["near"]=0
                    continue
                if state.get("hits",0)<2:
                    state.clear()
                    continue
                if not self.full and in_shelf:
                    continue
                if math.dist(wrist,state["first"])<size*.52:
                    continue
                bag=any(inside(wrist,box) for box in bags)
                if bag or min(far, math.dist(wrist,hip)/size) < .54:
                    state["near"]=state.get("near",0)+1
                    state["bag"]=state.get("bag",0)+int(bag)
                    if state["near"]>=2:
                        if state.get("bag",0)>=2:
                            result="hand_to_bag"
                        elif result is None:
                            result="hand_to_body"
                        state.clear()
                else:
                    state["near"]=state["bag"]=0
        self.last=current
        return result


REASONS={
    "hand_to_body":"An extended wrist moved near the torso or hip. Check the item and surrounding footage. Ordinary handling can look similar.",
    "hand_to_bag":"An extended wrist moved into the image area of a detected bag. Overlap alone cannot show insertion or possession.",
    "checkout_seen":"A visible hip center moved into the checkout zone. Confirm the item and match the transaction.",
    "exit_crossing":"A visible hip center moved into the exit zone. Confirm direction and item continuity before linking.",
}


class Behavior:
    def __init__(self, mode, zone, sensitivity, models):
        self.mode=mode
        self.sequence=Sequence(zone) if mode=="sequence" else None
        if mode in ("wrist_path","wrist_fit"):
            fitted=continuity.load(folder()/"wrist-fit.json") if mode=="wrist_fit" else None
            self.sequence=continuity.Review(zone,fitted)
        self.geometry=Geometry(mode,zone)
        self.models=models
        self.motion=v.Detector(zone,sensitivity)
        self.prior=-100
        self.recent=-100
        self.pose_frames=0
        self.bag_frames=0

    def step(self, raw, index):
        poses,bags=self.models.observe(raw)
        self.pose_frames+=bool(poses)
        self.bag_frames+=bool(bags)
        if self.sequence is not None:
            if self.sequence.observe(poses,bags,index):
                if self.mode in ("wrist_path", "wrist_fit"):
                    version = "Locally fitted" if self.mode=="wrist_fit" else "Original"
                    return dict(kind="wrist_path",offset=index/v.FPS,features=None,
                        reason=version+" model. A wrist appeared in the shelf area, then near the body or a bag in the image. Check the item and surrounding footage. This can be ordinary handling.")
                return dict(kind="handling_pattern",offset=index/v.FPS,features=None,
                    reason="A short sequence of wrist and torso movements matched an experimental pattern. Check item continuity and ordinary handling.")
            return None
        cue=self.geometry.classify(poses,bags,index)
        motion=self.motion.step(v._pixels(raw), index)
        if cue and index-self.prior>=v.FPS*4:
            self.prior=self.recent=index
            return dict(kind=cue, offset=index/v.FPS,reason=REASONS[cue],features=None)
        if self.mode=="interaction" and motion and index-self.recent>v.FPS*4:
            return motion
        return None

    def finish(self):
        if self.mode=="interaction" and self.recent<0:
            return self.motion.finish()
        return None
