"""Private generated Route31 exercise only. Positions are for a single cue frame."""
from collections import deque
from hashlib import sha256
from math import hypot,isfinite
from pathlib import Path
from tempfile import gettempdir
from threading import Event

from edge import markers as m,vision as v
from route31 import batch,clips


# Exact local generator encodings only. The detector gets no expected positions.
_GENERATED=frozenset("""
3b360059b6e0943e5ceb6ef68ffd8ab77c3e1c8f0b80c9948daccfba19e63f17
77e6ed9a9d47ea859912df03f52245dde7cc7464137a34970b944f8112d0fb26
2bf5d8b3f87531969da66f24d83b2e0b680ef3eb2e2400e483d0e98910b9984b
4765bb0f21497e558b63c13a0ff626a97d0405fad689812221e573b6686a2da3
fb730a7246849028a5e5b871517b32986599e65303407754c44668dfd0f43082
d18a0e19161727bd1174337e08b02d502b159b77347e2e26464b7a1600ac8083
f26b80a65cd090db5cccd207961bb076a19c30b9a4f57a17087a3b2a44d6a6fe
2cb4f2bc174d59ae326f0a70ed825fd8b323514a1439e7d1229f7ffc5de56688
21f8b3720f58ebe22abb492c4eabfaaab19c0c2f25b08f31e01408563d4e4906
a128943b43491fd9436adeb98365ca12e7c50a13d3e1a06a2a4d5481e8e5d8eb
391458a200adeebdebb7c46320a26a1453a04072203d8d99a576733b0797da98
c9499c1146cc5658314f05fe4443ff27a7e0d8495d3ee322133806ec3af0edfc
0bd5497386784bc3aa7abadc6292d3dfbb95b60aa116898d3ff22596a6c35a56
7905448325ef95d2b8967817a8037a016ae209f7b66e8a8233fe06ced68d5fcd
547293ba91d6197d0e7e6bd9bc3d94b58897cd2dd390d84a6248ad1498d3804f
e7225776a1d8af818b005f129b93ab0ae43cf0611344b5c9ffefd1ae77aad731
6f52a960cdea8da31da83ac9578dcc40c0f817f7c457673d93326e1c40893e53
""".split())
_MOVES={"shelf_seen","shelf_exit","basket_seen","basket_exit","gap"}
_LONG="c9499c1146cc5658314f05fe4443ff27a7e0d8495d3ee322133806ec3af0edfc"


def _source_frames(path):
    path=Path(path)
    if (not path.is_absolute() or path.drive.startswith("\\\\")
        or path.name not in {"generated.mp4","resumed.mp4"}):
        return 0
    root=Path(gettempdir()).resolve()
    if (path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file()
        or not 0<path.stat().st_size<=8*1024*1024):
        return 0
    digest=sha256(path.read_bytes()).hexdigest()
    if digest not in _GENERATED:
        return 0
    return (60 if digest==_LONG else 12)*v.FPS


def _center(tag,points):
    matches=[(x,y) for code,x,y in points if code==tag]
    if len(matches)!=1:
        return None
    x,y=matches[0]
    if not (isfinite(x) and isfinite(y) and 0<x<1 and 0<y<1):
        return None
    # A conflicting position inside a 48-pixel indicator is unsafe to highlight.
    if any(hypot((x-u)*v.W,(y-w)*v.H)<2*m.MIN_EDGE for code,u,w in points if code!=tag):
        return None
    return {"x":x,"y":y}


def _observe(frames):
    detector=batch.Reader(clips.AREAS)
    track=detector.events
    recent=deque(maxlen=m.DWELL)
    actual=[]
    anchors={}
    try:
        for index,frame in enumerate(frames):
            # Same two calls as batch.Reader.step. Use its actual episode state
            # on either side of the decision, never list order or marker rank.
            sample=detector.read.positions(frame)
            recent.append(sample)
            before={s.episode:k for k,s in track.open.items()}
            result=track.step(sample,index)
            if not result:
                continue
            after={s.episode:k for k,s in track.open.items()}
            for row in result["observations"]:
                episode,action,zone,tick=(row[k] for k in ("episode","action","zone","tick"))
                note=(episode,action,zone,tick)
                actual.append(note)
                if (action=="gap" or len(recent)!=m.DWELL or tick!=index-m.DWELL+1
                    or result["decision_tick"]!=index):
                    continue
                # On a shelf arrival the observer already closed the episode.
                # On a pickup it has just opened it. Missing association abstains.
                candidates={d[episode] for d in (before,after) if episode in d}
                if len(candidates)!=1:
                    continue
                tag,=candidates
                positions=[_center(tag,sample) for sample in recent]
                if all(positions):
                    anchors[note]=positions[0]
    finally:
        detector.finish()
    return actual,anchors,track.last+1


def locate(path,notes):
    """Map the complete ordered report to normalized x,y at each visible cue.

    Require a freshly generated, closed H.264 source in a disposable directory.
    Missing keys mean the caller must not highlight or infer a placement.
    """
    if type(notes) is not list or not 1<=len(notes)<=v.FILE_EVENTS*3*batch.MAX_UNITS:
        return {}
    expected=[]
    for row in notes:
        if type(row) not in (list,tuple) or len(row)!=4:
            return {}
        episode,action,zone,tick=row
        if (any(type(n) is not int for n in (episode,zone,tick))
            or type(action) is not str or action not in _MOVES or episode<1
            or not 0<=zone<=len(clips.AREAS)//4 or (action=="gap")!=(zone==0)
            or not 0<=tick<batch.MAX_SECONDS*v.FPS):
            return {}
        expected.append(tuple(row))
    if len(set(expected))!=len(expected):
        return {}
    try:
        count=_source_frames(path)
        if not count:
            return {}
        actual,anchors,decoded=_observe(v._frames(str(path),False,Event()))
    except (OSError,ValueError,TypeError,v.VisionError,clips.cv.error):
        return {}
    return anchors if expected==actual and count==decoded else {}
