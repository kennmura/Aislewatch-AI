"""Recompute the generated-only fits' metrics with the files already frozen."""
from unittest.mock import patch
import numpy as np
from aisle18.replay import load,digest
from . import procedural as p


def check(root):
    p.shape.setup()
    loc=p.loc
    folder=root/"fit"
    if load(folder/"start.json")!=p.config():
        raise ValueError("Changed configuration")
    net,alpha,constant=p.restore(folder)
    with patch.object(p.shape,"real_crops",p.deny_archive),patch.object(loc,"real_crops",p.deny_archive):
        locinfo=load(folder/"locator.json")
        with np.load(folder/"locator.npz",allow_pickle=False) as f:
            trees,cut=f["patch"],float(f["cutoff"])
        if cut!=locinfo["cutoff"] or locinfo["train_crops"]!=0:
            raise ValueError("Wrong locator")
        for split in ("validation","calibration"):
            x,y=loc.samples(split)
            scores=loc.infer(trees,x)[:,1]
            if split=="calibration" and cut!=loc.operating_point(y,scores):
                raise ValueError("Operating point did not reproduce")
            if loc.operating_metrics(y,scores>=(cut if split=="calibration" else .5))!=locinfo[split]:
                raise ValueError("Unreproduced locator metrics")
        report=load(folder/"fit.json")
        if len(report["history"])!=12 or report["train_examples"]!=7200:
            raise ValueError("Incomplete learning")
        # JSON numbers do not preserve NumPy precision. Derive the original
        # untrained comparator from the same generated float32 targets.
        _,train_y=p.shape.batch("train")
        original=np.median(train_y,axis=0)
        if not np.array_equal(original,constant):
            raise ValueError("Training median changed")
        vx,vy=p.shape.batch("validation")
        if p.shape.measure(vy,p.shape.predict(net,vx))!=report["history"][-1]:
            raise ValueError("Unreproduced validation")
        cx,cy=p.shape.batch("calibration")
        d=p.shape.predict(net,cx)
        if [dict(alpha=a,**p.shape.measure(cy,d*a)) for a in (0,.25,.50,.75,1.)]!=report["calibration"]:
            raise ValueError("Unreproduced calibration")
        dx,dy=p.shape.batch("diagnostic")
        expected=dict(none=p.shape.measure(dy,np.zeros_like(dy)),constant=p.shape.measure(dy,original),
                 learned=p.shape.measure(dy,p.shape.predict(net,dx)*alpha))
        if dict(fit=digest(folder/"fit.json"),results=expected)!=load(folder/"diagnostic.json"):
            raise ValueError("Unreproduced generated measurements")
    print("Omitted training archive. Recomputed locator validation, calibration and geometry readouts.")


if __name__=="__main__":
    check(p.HERE)
