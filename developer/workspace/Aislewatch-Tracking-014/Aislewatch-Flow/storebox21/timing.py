"""Read-only timing summaries for synthetic examples. No file or camera entry point."""
from math import isfinite
from statistics import median
from threading import Event
from xml.etree.ElementTree import Element, SubElement

from aisle20 import cadence
from storebox18.overlay import report_setting


def encoder(limit):
    """Create fixture metadata using the same formatter as the 0.18 preview."""
    node=Element("Encoder")
    if limit is not None:
        size=SubElement(node,"Resolution")
        SubElement(size,"Width").text="480"
        SubElement(size,"Height").text="320"
        SubElement(SubElement(node,"RateControl"),"FrameRateLimit").text=str(limit)
    return report_setting(node)


def summarize(samples):
    """Describe decoded timing, never qualify a source or invent frames."""
    samples=list(samples)
    if not samples:
        return {"state":"unknown"}
    bad={"state":"irregular"}
    if len(samples)<2 or not all(isfinite(t) and isfinite(dt) and dt>0 for t,dt in samples):
        return bad
    # Compute rate from successive decoded presentation times, not from a profile
    # or file header alone. Reject gaps, duplicate times and metadata disagreement.
    deltas=[b[0]-a[0] for a,b in zip(samples,samples[1:])]
    period=median(deltas)
    if (not 1/240 <= period <= 1 or
            any(abs(d-period)>1e-6 for d in deltas) or
            any(abs(t-i*period)>1e-6 or abs(dt-period)>1e-6
                for i,(t,dt) in enumerate(samples))):
        return bad
    fps=1/period
    if fps<15-1e-6:
        return {"state":"low","fps":fps}
    try:
        rate,seconds=cadence.clock(samples)
        rows={hz:cadence.grid(rate,seconds,hz) for hz in (10,15)}
    except ValueError:
        return {"state":"outside","fps":fps}
    counts={}
    for hz,slots in rows.items():
        indices=[idx for slot,idx,t,delta in slots]
        if (not indices or indices!=sorted(set(indices)) or min(indices)<0 or
                max(indices)>=len(samples) or
                any(abs(samples[idx][0]-t)>1e-6 for slot,idx,t,delta in slots)):
            return bad
        counts[str(hz)]=len(indices)
    return {"state":"observed","fps":rate,"seconds":seconds,"counts":counts}


def examples():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    # Separate generated inputs only. No source selection, model loading or networking.
    rows=[]
    def example(label,limit,series=()):
        rows.append(dict(label=label,encoder=encoder(limit),timing=summarize(series)))
    example("No encoder details",None)
    example("Substream limit only",8)
    example("Main stream limit only",30)
    for label,limit,scene,fps in [
        ("Slow original",30,"shelf",10),
        ("Different shelf",30,"shelf",25),
        ("Basket view",None,"basket",15),
        ("Untested rate",30,"shelf",18),
        ("Dropped image",30,"missing",30),
    ]:
        with TemporaryDirectory() as tmp:
            clip=cadence.imports.fixture(Path(tmp),scene,10,fps)
            samples=[(t,dt) for t,im,dt in cadence.frames(clip,Event(),60,62)]
            example(label,limit,samples)
    return dict(rates=list(cadence.RATES),examples=rows)
