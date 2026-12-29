"""Private clock-domain adapter. Does not recover missing samples."""
from dataclasses import replace

from aisle16.placement16 import _number
from aisle18.placement.frames import _limited
from aisle19 import repeat as r19
from aisle20 import mobile
from aisle20.stereo.geometry import CLOCK_TOL,Unclear,need

MAX_RATE_ERROR=.01
SUPPORT_TOL=.0005


def _normalize(frames,rig,witness,stop):
    need(type(rig.pulses) is tuple and len(rig.pulses)==3,"missing_sync")
    need(2<=len(frames)==len(witness)<=301,"missing_samples")
    pulses=[]
    for pair in rig.pulses:
        need(type(pair) is tuple and len(pair)==2,"malformed_sync")
        pulses.append((_number(pair[0]),_number(pair[1])))
    (x0,y0),(x1,y1),(x2,y2)=pulses
    need(x0<=_number(frames[0].t)<x1<_number(frames[-1].t)<=x2 and y0<y1<y2,
         "sync_span")
    offsets=[y-x for x,y in pulses]
    if max(offsets)-min(offsets)<=CLOCK_TOL:
        return rig,witness,None
    # Only external endpoint pulses determine the mapping. The interior pulse
    # and measured frames are controls, never fitting targets.
    rate=_number((y2-y0)/(x2-x0))
    need(abs(rate-1)<=MAX_RATE_ERROR,"unverified_rate")
    def convert(value):
        return _number(x0+(_number(value)-y0)/rate)
    need(abs(convert(y1)-x1)<=SUPPORT_TOL,"interior_pulse_mismatch")
    corrected=[]
    for frame,sample in zip(frames,witness,strict=True):
        r19._cancel(stop)
        t=convert(sample.timestamp)
        need(abs(t-_number(frame.t))<=SUPPORT_TOL,"unverified_capture_time")
        corrected.append(replace(sample,timestamp=t))
    # Preserve actual residuals so that the unchanged M20 clock checks still run.
    return replace(rig,pulses=tuple((x,convert(y)) for x,y in pulses)),tuple(corrected),rate


def review(raw,zones,frames,rig,witness,measured,*,source_sha256,stop=None):
    """Use a measured clock conversion only. Never bypass or edit a placement check."""
    r19._cancel(stop)
    rate=None
    reason="invalid_clock_evidence"
    try:
        frames=_limited(frames,301)
        rig,witness,rate=_normalize(frames,rig,_limited(witness,301),stop)
    except Unclear as exc:
        reason=str(exc)
    except (TypeError,ValueError,ArithmeticError,LookupError,AttributeError):
        pass
    else:
        result=mobile.review(raw,zones,frames,rig,witness,measured,source_sha256=source_sha256,stop=stop)
        return dict(result,clock_rate=rate)
    return dict(reason=reason,state="open",events=[],reopened=False,clock_rate=None,
                research_only=True,commercial_release=False,alerts_enabled=False,staff=None)
