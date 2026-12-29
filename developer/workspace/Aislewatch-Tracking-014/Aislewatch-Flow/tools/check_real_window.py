"""Replay authorized real recordings through the two-stage evidence path.

Usage from the development package:
    python -m tools.check_real_window --require-full /private/path/view.mp4

Uses the production file decoder and the live frame consumer. The test does
not start a server, contact any device, use a model or send notifications.
It tests evidence timing in source samples, not end-to-end live latency.
"""
import argparse
from collections import deque
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event
from unittest.mock import patch

import numpy as np

from edge import vision as v


def probe(path):
    args = ["ffprobe", "-v","error", "-protocol_whitelist","file", "-format_whitelist",
            "mov,mp4,m4a,3gp,3g2,mj2,avi,matroska,webm,mpegts",
            "-show_entries", "stream=codec_type,codec_name,width,height,avg_frame_rate,duration,nb_frames",
            "-of","json",str(path)]
    data = subprocess.check_output(args,timeout=20,env=v._env())
    return json.loads(data)["streams"]


def thumbnail(raw):
    luma = np.frombuffer(raw,dtype=np.uint8,count=v.SIZE)
    return luma.reshape(18,20,32,20).mean(axis=(1,3),dtype=np.float32)


def measure(clip):
    streams = probe(clip["clip"])
    if len(streams)!=1 or streams[0]["codec_name"]!="h264" or Fraction(streams[0]["avg_frame_rate"])!=v.FPS:
        raise ValueError("Expected exactly one silent H.264 video stream at 5 fps.")
    count = round(clip["duration"]*v.FPS)
    command = ["ffmpeg","-v","error","-xerror","-i",str(clip["clip"]),
               "-pix_fmt","yuv420p","-f","rawvideo","pipe:1"]
    video = subprocess.check_output(command,timeout=30,env=v._env())
    if len(video)!=count*v.NBYTES:
        raise ValueError("Decoded frame count and recorded duration disagree.")
    return np.stack([thumbnail(video[i:i+v.NBYTES]) for i in range(0,len(video),v.NBYTES)])


def check(source):
    source = Path(source).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Supply a local recording.")
    stream = next(s for s in probe(source) if s["codec_type"]=="video")
    if Fraction(stream["avg_frame_rate"])<v.FPS:
        raise ValueError("Provide an unmodified recording of at least five frames per second.")
    with source.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    report = {"recording":source.name, "sha256":digest, "stream":stream, "events":[]}
    stop = Event()
    originals = deque(maxlen=v.HISTORY)
    file_decoder = v._frames
    tick = -1

    def frames(path, live, token):
        nonlocal tick
        if not live:
            raise ValueError("The live evidence consumer is required.")
        for tick, raw in enumerate(file_decoder(path,False,token)):
            originals.append(thumbnail(raw))
            yield raw

    def verify(info):
        decoded=measure(info)
        first=round(info["clip_start"]*v.FPS)
        start=first-(tick-len(originals)+1)
        if start<0 or start+len(decoded)>len(originals):
            raise ValueError("Evidence refers to unknown source frames.")
        reference=np.stack(list(originals)[start:start+len(decoded)])
        error=float(np.abs(decoded-reference).mean(axis=(1,2)).max())
        if error>5:
            raise ValueError("Decoded clip does not correspond to the buffered frames.")
        return {"ready_at_sample":tick,"start":info["clip_start"],"duration":info["duration"],
                "frames":len(decoded),"max_luma_mae_32x18":round(error,3)}

    def publish(event):
        first=verify(event)
        item={"cue":event["kind"],"peak":event["offset"],"initial":first}
        report["events"].append(item)
        def replace(info):
            if "extended" in item:
                raise ValueError("Duplicate replacement.")
            current=verify(info)
            peak=round(item["peak"]*v.FPS)
            expected_start=max(0,peak-10*v.FPS)
            if (current["start"]!=expected_start/v.FPS
                    or current["frames"]!=peak+5*v.FPS-expected_start
                    or current["frames"]<=first["frames"]):
                raise ValueError("Wrong extended window.")
            info["clip"].replace(event["clip"])
            item["extended"]=current
        return replace

    with tempfile.TemporaryDirectory() as tmp, patch.object(v,"_frames",frames), \
            patch.dict(os.environ,AISLEWATCH_POSE_MODEL=""):
        v.run(str(source),True,[0,0,1,1],50,Path(tmp),stop,lambda _:None,publish,lambda _:None)
    for item in report["events"]:
        if round(item["peak"]*v.FPS)+5*v.FPS-1<=tick and "extended" not in item:
            raise ValueError("A full post-event interval was available without a saved extension.")
    report["source_samples"]=tick+1
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings",nargs="+",type=Path)
    parser.add_argument("--require-full",action="store_true",help="Require a 15-second extension in each recording")
    args=parser.parse_args()
    failed=False
    for path in args.recordings:
        report=check(path)
        print(json.dumps(report), flush=True)
        if not any("extended" in item and (not args.require_full or item["extended"]["frames"]==15*v.FPS)
                   for item in report["events"]):
            failed=True
    if failed:
        parser.error("At least one recording did not supply the required evidence window.")


if __name__=="__main__":
    main()
