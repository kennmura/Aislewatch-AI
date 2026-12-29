"""Generate paired engineering evidence. No input media or release integration."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from json import dumps
from sys import argv

from aisle20 import mobile
from aisle20.mobile.fixtures import cases
from . import review
from .fixtures import generate,make,VARIANTS

STAGES={"development":(211,4),"holdout":(21973,16)}


def _rows(stage):
    if stage=="original":
        for case in cases():
            yield None,case
    else:
        for tr in generate(*STAGES[stage]):
            for variant in VARIANTS:
                yield tr,make(tr,variant)


def _decision(out):
    if out["reopened"]:
        return "reopened"
    return "pending" if out["state"]=="open" else out["state"]


def _matches(tr,c,out):
    events=out["events"]
    if _decision(out)!=c.expected:
        return False
    if c.expected=="pending":
        return not events
    if tr is None:
        return True
    expected=[(tr.kind,tr.start+tr.release,tr.start+tr.release+4)]
    if c.expected=="reopened":
        end=tr.start+tr.release+5+tr.extra+3
        expected.append(("reopen",end,end))
    return len(events)==len(expected) and all(
        (v["kind"],v["seconds"],v["confirmed_at"],v["destination"],v["episode"])==
        (k,free/10,end/10,"store",events[0]["episode"])
        for v,(k,free,end) in zip(events,expected))


def _evaluate(tr,c):
    def fingerprint():
        return sha256(repr(c.inputs()).encode()).hexdigest()
    fixed=fingerprint()
    source=c.e.data["source_sha256"]
    before=mobile.review(*c.inputs(),source_sha256=source)
    if fingerprint()!=fixed:
        raise AssertionError("Primary input modified")
    after=review(*c.inputs(),source_sha256=source)
    if fingerprint()!=fixed:
        raise AssertionError("Candidate input modified")
    if any(x["research_only"] is not True or x["commercial_release"] is not False or
           x["alerts_enabled"] is not False or x["staff"] is not None for x in (before,after)):
        raise AssertionError("Research flags")
    return dict(trajectory=None if tr is None else tr.index,name=c.name,input_digest=fixed,
                physical=c.physical,expected=c.expected,primary=_decision(before),candidate=_decision(after),
                primary_reason=before["reason"],candidate_reason=after["reason"],rate=after["clock_rate"],
                primary_events=before["events"],candidate_events=after["events"],
                matches=_matches(tr,c,after),events_changed=before["events"]!=after["events"])


def report(stage):
    rows=[_evaluate(tr,c) for tr,c in _rows(stage)]
    by_group={}
    for k in ("primary","candidate"):
        by_group[k]={key:dict(Counter(r[k] for r in rows if r["physical"]==key))
                     for key in ("return","withdrawal","unconfirmed")}
    def count(action):
        return sum(action(row) for row in rows)
    metrics=dict(n=len(rows),event_changes=count(lambda r:r["events_changed"]),
                 reason_changes=count(lambda r:r["primary_reason"]!=r["candidate_reason"]),
                 newly_supported=count(lambda r:r["primary"]=="pending" and r["candidate"]!="pending"),
                 previously_supported_changed=count(lambda r:r["primary"]!="pending" and r["events_changed"]),
                 originally_withheld_returns=count(lambda r:r["physical"]=="return" and r["primary"]=="pending"),
                 recovered_returns=count(lambda r:r["physical"]=="return" and r["primary"]=="pending"
                                         and r["candidate"] in ("cart","basket")),
                 failures=count(lambda r:not r["matches"]))
    return dict(stage=stage,release="NO-GO",generated_only=True,metrics=metrics,physical=by_group,
                trajectories=[] if stage=="original" else [asdict(t) for t in generate(*STAGES[stage])],
                rows=rows)


if __name__=="__main__":
    print(dumps(report(argv[1]),indent=2,allow_nan=False))
