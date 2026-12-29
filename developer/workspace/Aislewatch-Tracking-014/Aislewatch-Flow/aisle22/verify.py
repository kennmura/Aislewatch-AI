"""Internal D22 reproducibility. Reads only stored development predictions, not media."""
from pathlib import Path
import json
from aisle18.replay import load,digest
from . import contest,contest_score,exclusive,exclusive_score
from . import procedural as p,crossfit as exp,procedural_score,verify_fit


def compare():
    baseline=contest_score.summarize(contest.HERE/"pred2")
    if baseline!=load(contest.HERE/"scores.json"):
        raise ValueError("Contested assignment changed")
    improved=exclusive_score.check(exclusive.HERE/"pred")
    if improved!=load(exclusive.HERE/"scores.json"):
        raise ValueError("Exclusive pixels changed")
    print("Pair challenges",baseline["paired_counts"]["both"],improved["paired_counts"]["both"],
          "complete retained links",improved["impacts"]["both"]["remaining"],flush=True)


def replicated():
    root=p.HERE
    first=root/"native"
    final=root/"replication"
    before=load(first/"freeze.json")
    after=load(final/"freeze.json")
    if (before["code"]!=digest(root/"crossfit_before.py") or dict(before,code=after["code"])!=after
            or after!=exp.stamp(root/"fit",root/"policy")):
        raise ValueError("Trial contract mismatch")
    for k in exp.CASES:
        raw=load(first/(k+".json"))
        saved=exp.measure.verified(final,k)
        if raw["source_sha256"]!=saved["source_sha256"]:
            raise ValueError("Source changed")
        for arm in exp.ARMS:
            if not exp.fast.same_payload(raw["results"][arm],saved["results"][arm]):
                raise ValueError("Replication failure")
    data,report=procedural_score.evaluate(final)
    if json.loads(json.dumps(report,allow_nan=False))!=load(root/"score/sensitivity.json"):
        raise ValueError("Scoring drift")
    print("Reproduced four alternatives including dense checks",report["table"],flush=True)


if __name__=="__main__":
    compare()
    verify_fit.check(p.HERE)
    replicated()
