"""Recompute 0.19 development scoreboards, never a commercial decision."""
from aisle18.replay import RUNS,load
from aisle18.verify import check
from . import score,diagnose,combine,quality_score,transport_score,hand_audit
from .repeat import compare


def confirm(folder,results,details="sensitivity.json"):
    rows,summary = results
    check(folder,rows)
    if load(folder/details)!=summary:
        raise ValueError("Changed supplementary arithmetic: "+str(folder))
    if "same_window" in summary:
        print(folder.parent.name,"same-window checks OK",flush=True)


def verify():
    from . import support_score,full_score,hand_follow_score,dense
    s = RUNS/"shape19"
    g = RUNS/"geometry19"
    j = RUNS/"joint19"
    k = RUNS/"transport19"
    h = RUNS/"hand19"
    confirm(s/"scores",score.assess(s/"inference",s/"fit2"))
    confirm(s/"track_scores",diagnose.evaluate(s/"track",s/"fit2",s/"motion"))
    confirm(j/"scores",combine.analyze(j/"raw"),"details.json")
    common = (s/"fit2",g/"fit",j/"raw",g/"inference")
    confirm(g/"scores",quality_score.evaluate(*common))
    confirm(k/"scores",transport_score.evaluate(*common,k/"pred"))
    q = RUNS/"support19"
    confirm(q/"scores",support_score.evaluate(*common,q/"pred"))
    f = RUNS/"full19"
    confirm(f/"scores",full_score.score(f))
    from . import detail_score,detail
    if detail_score.upstream(detail.HERE/"flow")!=load(detail.HERE/"flow.json"):
        raise ValueError("Changed detail controls")
    confirm(detail.HERE/"scores",detail_score.evaluate(detail.HERE/"direct"))
    if dense.evaluate(dense.STUDY)!=load(dense.STUDY/"dense.json"):
        raise ValueError("Dense visibility changed")
    if hand_follow_score.audit(h/"qpred")!=load(h/"qcoverage.json"):
        raise ValueError("Corrected hand evidence changed")
    if hand_audit.audit(h/"pred",j/"raw")!=load(h/"coverage.json"):
        raise ValueError("Hand evidence changed")
    if compare.report()!=load(RUNS/"repick19"/"controls.json"):
        raise ValueError("Repeat evidence changed")
    print("0.19 private development only. NO-GO. Hand and placement accuracy unverified.")


if __name__=="__main__":
    verify()
