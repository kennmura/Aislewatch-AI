"""Reproduction of internal developer tests only. Does not run on real evaluation media."""
import json
import numpy as np
from aisle18.replay import digest,load,RUNS
from aisle19.verify import confirm
from . import onset,onset_score,fast,fast_score,texture,texture_eval,burst,burst_eval,refresh,refresh_score
from .placement.compare import report as placement
from .stereo.compare import report as stereo
from .transactions.__main__ import report as checkout


def same(expected,observed,group):
    if expected!=observed:
        raise ValueError("Changed private records for "+group)
    print("Recomputed",group,flush=True)


def synthetic():
    texture.setup()
    source=texture.HERE/"fit"
    net,cut=texture.restore(source)
    for family,eval_fn,name in [(texture,texture_eval,"X20"),(burst,burst_eval,"Y20")]:
        folder=family.HERE/"fit"
        outputs=load(folder/"diagnostic.json")
        same(digest(folder/"frozen.json"),outputs["freeze"],name+" model receipt")
        same(family.stamp(),load(folder/"settings.json"),name+" settings")
        if name=="X20":
            values=texture.scores(net,np.array([texture.sample(i) for i in texture.GROUPS["diagnostic"]]))
            expected={k:dict(overall=texture.summarize(v,cut[k]),ordinary=texture.summarize(v[::2],cut[k]),
                  shared_palette=texture.summarize(v[1::2],cut[k]),
                  identical_ambiguity_accepted=int((v[:,0]>=cut[k]).sum())) for k,v in values.items()}
            receipt=eval_fn.receipt(source)
        else:
            trees,cut=burst.restore(folder)
            values=burst.scores(trees,burst.features(net,"diagnostic"))
            expected={k:dict(overall=texture.summarize(v,cut[k]),ordinary=texture.summarize(v[::2],cut[k]),
                   similar=texture.summarize(v[1::2],cut[k])) for k,v in values.items()}
            receipt=eval_fn.stamp(folder)
        same(expected,outputs["result"],name+" generated diagnostics")
        crops=load(family.HERE/"crops.json")
        same(receipt,crops["receipt"],name+" crop provenance")
        same(cut,crops["cut"],name+" operating points")
        same(eval_fn.summarize(crops["rows"],cut),crops["totals"],name+" exposure accounting")


def main():
    from . import agreement,agreement_score,path,path_score,path_audit
    from . import imports,import_score,cadence,cadence_score
    same(import_score.read(imports.HERE/"pred"),load(imports.HERE/"geometry.json"),"I20 pixel trajectory")
    same(cadence_score.evaluate(cadence.HERE/"pred2"),load(cadence.HERE/"geometry.json"),"C20 timestamp mapping")
    from .mobile.compare import report as mobile
    same(mobile(),load(RUNS/"mobile20"/"controls.json"),"moving equipment")
    for folder,method,file in [("rest20",placement,"controls"),("stereo20",stereo,"controls"),
                               ("transactions20",checkout,"comparison")]:
        record=json.loads((RUNS/folder/(file+".json")).read_text(encoding="utf-8-sig"))
        same(method(),record,folder)
    confirm(onset.HERE/"scores",onset_score.evaluate(onset.HERE/"pred"))
    same(fast_score.compare(fast.HERE/"pred"),load(fast.HERE/"comparison.json"),"fast equivalence")
    synthetic()
    confirm(refresh.HERE/"scores",refresh_score.evaluate(refresh.HERE/"pred"))
    confirm(agreement.HERE/"scores",agreement_score.evaluate(agreement.HERE/"pred"))
    confirm(path.HERE/"scores",path_score.evaluate(path.HERE/"pred"))
    same(path_audit.audit(),load(path.HERE/"dense.json"),"V20 dense samples")
    print("NO-GO. No operational evidence or release authority.")


if __name__=="__main__":
    main()
