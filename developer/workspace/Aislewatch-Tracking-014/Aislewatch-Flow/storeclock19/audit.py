"""Strict FFmpeg framehash parser for the generated FFV1 fixture.

Decode timestamps are presentation timing only. Invalid or unavailable
acquisition records cannot be substituted with media timing or arrival.
"""
from dataclasses import dataclass
from hashlib import sha256
from fractions import Fraction
import json
import re
from storebox19.timeline import Timeline,Tick,SessionLost,integer
from .fixture import N,PERIOD,SIZE,pattern


def require(ok,why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Picture:
    pts_ms: int
    sha256: str


def parse(text):
    """One known stream. Refuse missing timestamps, ambiguity and precision loss."""
    require(type(text) is str and text.isascii() and 0<len(text)<=16384,"table")
    lines=text.splitlines()
    require(10<len(lines)<=10+N and all(len(row)<=192 for row in lines),"rows")
    headers=("#format: frame checksums","#version: 2","#hash: SHA256")
    require(tuple(lines[:3])==headers,"hash format")
    require(re.fullmatch(r"#software: Lavf[0-9]+(?:\.[0-9]+){2}",lines[3]),"writer")
    timebase=re.fullmatch(r"#tb 0: ([1-9][0-9]{0,8})/([1-9][0-9]{0,8})",lines[4])
    require(timebase,"timebase")
    ms=1000*Fraction(int(timebase[1]),int(timebase[2]))
    require(lines[5:8]==["#media_type 0: video","#codec_id 0: rawvideo",
                         "#dimensions 0: 160x90"],"stream profile")
    require(lines[8]=="#sar 0: 0/1","sample aspect")
    require([k.strip() for k in lines[9].split(",")]==[
        "#stream#","dts","pts","duration","size","hash"],"column order")
    rows=[]
    for line in lines[10:]:
        fields=[k.strip() for k in line.split(",")]
        require(len(fields)==6 and all(re.fullmatch(r"0|[1-9][0-9]{0,16}",v) for v in fields[:5])
                and re.fullmatch(r"[0-9a-f]{64}",fields[5]),"malformed timestamp or digest")
        stream,dts,pts,duration,size=map(int,fields[:5])
        require(stream==0 and dts==pts and size==SIZE and duration*ms==PERIOD,"decode profile")
        stamp=pts*ms
        require(stamp.denominator==1 and integer(int(stamp)),"timestamp precision")
        require(not rows or stamp>rows[-1].pts_ms,"timestamp reset")
        rows.append(Picture(int(stamp),fields[5]))
    return rows


def validate_generation(records):
    require(type(records) is list and len(records)==N,"missing generator clock")
    observations={}
    prior=-1
    for n,r in enumerate(records):
        require(type(r) is dict and set(r)=={"slot","sha256","generated_ns","buffered_ns"},
                "producer schema")
        g,b=r["generated_ns"],r["buffered_ns"]
        require(integer(r["slot"]) and r["slot"]==n and integer(g) and integer(b)
                and prior<g<=b,"producer order")
        require(n*PERIOD*1000000<=g<(n*PERIOD+PERIOD//2)*1000000,"generator missed schedule")
        prior=b
        key=sha256(pattern(n)).hexdigest()
        require(key==r["sha256"] and key not in observations,"ambiguous or changed source")
        observations[key]=(n,g//1000000,b//1000000)
    return observations


def inspect(records,text):
    source=validate_generation(records)
    frames=parse(text)
    observed=set()
    skipped=[]
    warmed=[]
    passed=[]
    gate=Timeline()
    generation=None
    previous=-1
    irregular=False
    try:
        for frame in frames:
            require(frame.sha256 in source,"unknown picture")
            slot,capture,received=source[frame.sha256]
            require(slot>previous,"duplicate or reordered picture")
            if slot!=previous+1 or generation is None:
                skipped.extend(range(previous+1,slot))
                if generation is not None:
                    gate.end(generation)
                # PTS origin is fixed by the generated fixture; never rebase a shifted input.
                require(frame.pts_ms==slot*PERIOD,"unbound presentation origin")
                generation=gate.begin(capture)
            observed.add(slot)
            previous=slot
            ticket=gate.ingest(generation,Tick(slot,frame.pts_ms,capture),received)
            irregular |= frame.pts_ms!=slot*PERIOD
            (passed if ticket is not None else warmed).append(slot)
        require(not irregular,"presentation timeline altered")
    except SessionLost as exc:
        raise ValueError("clock guard "+str(exc)) from None
    finally:
        if generation is not None:
            gate.end(generation)
    skipped.extend(range(previous+1,N))
    require(len(observed)+len(skipped)==N and len(warmed)+len(passed)==len(observed),
            "slot accounting")
    return dict(scheduled=N,decoded=len(frames),missing_slots=skipped,warmup=warmed,
                continuous_samples=passed,unavailable=N-len(passed),
                pts_ms=[r.pts_ms for r in frames],physical_availability=None)


def compare(records,media):
    require(type(media) is dict and set(media)=={"full","gap","shift","drift",
            "legacy_count","legacy_repeat_slots"},"media schema")
    good=inspect(records,media["full"])
    broken=inspect(records,media["gap"])
    require(good["missing_slots"]==[] and broken["missing_slots"]==[8],"gap regression")
    require(type(media["legacy_count"]) is int and media["legacy_count"]==N and
            media["legacy_repeat_slots"]==[8],"legacy resampling mismatch")
    failures={}
    for key,reason in (("shift","unbound presentation origin"),("drift","clock guard drift")):
        try:
            inspect(records,media[key])
        except ValueError as exc:
            require(str(exc)==reason,"unexpected "+key+" outcome")
            failures[key]=reason
        else:
            raise ValueError("Clock failure accepted")
    return dict(status="NO-GO",profile="generated FFV1 160x90, 5 Hz",
                legacy_resampled=N,legacy_duplicate_slot=8,
                original=good,deleted_frame=broken,rejected=failures,
                physical_capture=None,physical_latency=None,field_coverage=None)


def canonical(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"))


def verify(records,media,reported):
    actual=compare(records,media)
    require(canonical(reported)==canonical(actual),"coverage mismatch")
    return actual
