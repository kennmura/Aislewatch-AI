"""Reconcile private timing, item, model and equivalence records. No fresh media."""
from aisle18.replay import digest,load
from . import fraction as f, fraction_score, lineage, parallel, parallel_score
from . import transition as z, transition_eval as e


def check():
    if fraction_score.check(f.HERE/"pred3")!=load(f.HERE/"scores.json"):
        raise ValueError("Source ledger changed")
    lineage.verify(lineage.HERE/"readers")
    print("Five accepted generated clocks, three rejections, nine decoded ledgers",flush=True)
    result=parallel_score.check(parallel.HERE/"run")
    if result!=load(parallel.HERE/"comparison.json"):
        raise ValueError("Parallel tracker mismatch")
    print("Retired material. Exact Q19 and F20 comparison",result["totals"],flush=True)
    fit=z.HERE/"fit"
    report=load(fit/"diagnostic.json")
    trees,cut=z.restore(fit)
    if load(fit/"start.json")!=z.stamp() or report["freeze"]!=digest(fit/"frozen.json"):
        raise ValueError("Training receipt")
    z.cv.setNumThreads(1)
    if z.summarize(z.grouped(trees,z.matrix("diagnostic")),cut)!=report["results"]:
        raise ValueError("Generated comparison changed")
    paths=load(z.HERE/"sequences.json")
    if (paths["receipt"]!=e.stamp(fit) or paths["cut"]!=cut or paths["staff"] is not None or
            paths["placement"] is not None or paths["commercial_release"] is not False or
            e.validate(paths["rows"],cut)!=paths["totals"]):
        raise ValueError("Unverified transition")
    print("Transition study remains rejected",paths["totals"],flush=True)


if __name__=="__main__":
    check()
