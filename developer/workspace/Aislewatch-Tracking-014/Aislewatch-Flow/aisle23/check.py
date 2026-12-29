"""Replay private decisions and prove that failure flags have not been recoded."""
from pathlib import Path
import sys
import numpy as np
from aisle18.replay import digest,load
from . import trials as t, shake as s, radial as a, setvote as b, symmetric as f


def check_assignments(fit,groups,methods,key):
    for label,rows,stats in groups:
        expected=fit[label]
        if [q["seed"] for q in rows]!=list(expected):
            raise ValueError("Missing family")
        baseline=None
        for name in methods:
            data=np.array([r[key][name] for r in rows])
            if data.shape!=(len(expected),2) or not np.isin(data,[-1,0,1]).all():
                raise ValueError("Bad assignment")
            good={i for i,v in enumerate(data[:,0]) if v==1}
            if baseline is None:
                if name!="z21":
                    raise ValueError("Wrong comparator")
                baseline=good
            wrong=sum(v==-1 for v in data[:,0].tolist())
            copies=sum(bool(v) for v in data[:,1])
            gains=len(good-baseline)
            losses=len(baseline-good)
            observed=stats[name]
            numbers=(observed["n"],observed.get("correct",observed.get("supported")),
                 observed.get("pending",observed.get("declined")),observed["wrong"],
                 observed.get("resolved_copies",observed.get("ambiguous_accepted")),
                 observed["gained"],observed["lost"])
            if numbers!=(len(expected),len(good),len(expected)-len(good)-wrong,wrong,copies,gains,losses):
                raise ValueError("Reconciliation failed")
            reject=bool(wrong or copies or losses or not gains)
            if observed.get("reject",observed.get("rejected")) is not reject:
                raise ValueError("Unsupported decision")
        print("Recounted",label,len(rows),len(methods),flush=True)


def verify():
    if sys.argv[1:]:
        raise ValueError("No user inputs")
    arms=[*a.MODELS,*b.ARMS]
    groups=[*a.SPLIT.values(),*b.SPLITS.values(),*f.SPLITS.values(),s.SEEDS,t.SEEDS]
    if sum(map(len,groups))!=len(set().union(*groups)):
        raise ValueError("Generated cohorts overlapped")
    for module in (t,s):
        root=module.HERE/"pred"
        extra=[] if module==t else [Path(s.__file__)]
        if load(root/"freeze.json")!=t.freeze(module.HERE,module.SEEDS,module.MODES,extra):
            raise ValueError("Native source changed")
        expected=load(root/"counts.json")
        if expected["operational"] is not False or expected["real_evidence"]!=0:
            raise ValueError("Generated evidence contamination")
        if module==t:
            if t.summary(load(root/"rows.json"),t.SEEDS,t.MODES,t.POSITIVE)!=expected:
                raise ValueError("N23 mismatch")
        else:
            raw,corrected=[load(root/(k+".json")) for k in ("raw","corrected")]
            for rows,arm in zip([raw,corrected],["raw","corrected"]):
                if t.summary(rows,s.SEEDS,s.MODES,s.POSITIVE)["counts"]!=expected[arm]:
                    raise ValueError("S23 mismatch")
            for mode in s.MODES:
                delta=[int(d["proposed"]==1)-int(c["proposed"]==1)
                       for c,d in zip(raw,corrected,strict=True) if c["case"]==mode]
                if expected["changes"][mode]!=dict(lost=delta.count(-1),gained=delta.count(1)):
                    raise ValueError("Changed losses")
            if expected["corrected"]["rotating"]["lost"]!=31:
                raise ValueError("Rotation failure missing")
    a.restore()
    base=a.HERE/"results"
    proof=load(base/"score.json")
    if proof["frozen"]!=digest(a.FIT/"frozen.json") or proof["commercial_release"] is not False:
        raise ValueError("A23 reference")
    parts=[]
    for key in ("diagnostic","shift"):
        book=load(base/(key+".json"))
        if book["frozen"]!=proof["frozen"] or book["split"]!=key:
            raise ValueError("A23 partition")
        parts.append((key,book["rows"],proof["reports"][key]))
    check_assignments(a.SPLIT,parts,a.MODELS,"assignments")
    for module in (b,f):
        module.restore()
        trial=load(module.HERE/"report.json")
        if trial["ref"]!=digest(module.FIT/"frozen.json") or trial["commercial_release"] is not False:
            raise ValueError("Joint reference")
        check_assignments({k:module.SPLITS["diagnostic"] for k in module.ENV},
            [(k,trial["report"][k]["rows"],trial["report"][k]["stats"]) for k in module.ENV],arms,"votes")
    # Independently show the regression from real input permutations on the fixture.
    pair=a.views(101005,False)[0]
    reversed_pair=[pair[0],pair[1][::-1]]
    if np.array_equal(b.features(pair)[1],b.features(reversed_pair)[1][::-1]):
        raise ValueError("Original order dependence not reproduced")
    if not np.array_equal(f.features(pair)[1],f.features(reversed_pair)[1][::-1]):
        raise ValueError("Corrected order dependence")
    print("Generated and retired history only. Failed analyses stay superseded.")


if __name__=="__main__":
    verify()
