"""Generated activity clips only. No recorder, application DB or notification path."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import os
import socket
from edge import vision
from storebox17 import doctor


@contextmanager
def fixture():
    with TemporaryDirectory() as tmp, patch.dict(os.environ, AISLEWATCH_POSE_MODEL="",
        AISLEWATCH_PHONE_ENABLED="0"), patch.object(socket,"socket",side_effect=AssertionError("No sockets")):
        root = Path(tmp)
        target = root/"generated.mp4"
        doctor.generate(vision,vision.ffmpeg(),target,10,0)
        raw = list(vision._frames(str(target),False,Event()))
        if len(raw)!=10*vision.FPS or any(len(p)!=vision.NBYTES for p in raw):
            raise ValueError("Incomplete generated fixture")
        yield root,raw


def baseline(root,raw):
    times = []
    previews = []
    elapsed = [0]
    encode = vision._encode
    def frames(*_):
        for frame in raw:
            elapsed[0] += 200
            yield frame
    def slow(*args):
        encode(*args)
        elapsed[0] += 6000
    def collect(event):
        times.append(elapsed[0])
    with TemporaryDirectory(dir=root) as temp, patch.object(vision,"_frames",frames), \
            patch.object(vision,"_encode",slow):
        vision.run("generated",True,[0,0,1,1],50,Path(temp),Event(),
                   lambda data:previews.append(elapsed[0]),collect,lambda status:None)
    if len(times)!=1:
        raise ValueError("Expected one activity clip")
    last = max(t for t in previews if t<times[0])
    return dict(delay_injected_ms=6000,stale_events_accepted=len(times),
                preview_age_at_callback_ms=times[0]-last)


if __name__=="__main__":
    with fixture() as data:
        print(baseline(*data))
