"""Frozen X20 veto diagnostics on development crops. Does not edit or train on tracks."""
from collections import defaultdict
from pathlib import Path
from threading import Event
from itertools import combinations
import sys,time
import cv2 as cv
import numpy as np
from aisle16.follow import crop,pixel,iou
from aisle16.history import as_size,normalize
from aisle18 import measure as m
from aisle18.replay import ROOT,CASES,inputs,load,digest,write,memory,frames
from aisle19 import full,dense
from . import texture


def receipt(fit):
    return dict(method=digest(Path(__file__)),model=digest(fit/"frozen.json"),config=texture.stamp(),
                q19=digest(full.HERE/"native"/"predictions.json"),
                assignments=digest(full.HERE/"scores"/"links.csv"),
                readings={k:digest(dense.STUDY/(k+".csv")) for k in ("A","B")})


def samples(labels,assigned,tracks,extra):
    requests=defaultdict(list)
    comparisons=[]
    simultaneous=defaultdict(list)
    for r in labels:
        name=r["case"]
        key=assigned.get(name)
        for mark in ("source","carry"):
            n=int(r[mark+"_frame"])
            requests[n].append((name,mark,normalize(r,mark)))
            if key:
                valid=[p for p in tracks[key]["points"] if p[1] is not None and abs(n/30-p[0])<=.10000001]
                if not valid:
                    raise ValueError("Matched trajectory missing point")
                chosen=min(valid,key=lambda p:(abs(n/30-p[0]),p[0]))
                requests[round(chosen[0]*30)].append((name,"automatic_"+mark,chosen[1:5]))
        comparisons.append(("assisted",name,name,"source","carry"))
        if key:
            comparisons.append(("Q19",name,name,"automatic_source","automatic_carry"))
        for case,n in dense.additional(r):
            if extra[case,n]:
                simultaneous[n].append((case,extra[case,n]))
    for n,pairs in simultaneous.items():
        for (a,ab),(b,bb) in combinations(pairs,2):
            if iou(as_size(ab),as_size(bb))>0:
                continue
            label="simultaneous_"+str(n)
            requests[n].extend([(a,label,ab),(b,label,bb)])
            comparisons.extend([("rival",a,b,"source",label),("rival",b,a,"source",label),
                                ("control",a,a,"source",label),("control",b,b,"source",label)])
    return requests,comparisons


def extract(video,requests,end):
    chips={}
    count=0
    for t,im,period in frames(video,Event(),30,1800):
        if t>=end:
            break
        if abs(period-1/30)>1e-6 or abs(t-count/30)>1e-6:
            raise ValueError("Missing sample")
        for name,mark,box in requests.get(count,[]):
            roi=crop(im,pixel(box,im))
            if min(roi.shape[:2])<4:
                raise ValueError("Unsupported patch")
            chips[name,mark]=cv.resize(roi,(32,32),interpolation=cv.INTER_AREA)
        count+=1
    if count!=end*30:
        raise ValueError("Truncated recording")
    return chips


def summarize(rows,cut):
    totals={}
    for group,n in (("assisted",23),("Q19",19),("control",None),("rival",None)):
        selected=[r for r in rows if r["group"]==group]
        if n is not None and (len(selected)!=n or len({r["case"] for r in selected})!=n):
            raise ValueError("Missing or duplicated pair")
        if group in ("control","rival") and not selected:
            totals[group]=None
            continue
        totals[group]=dict(n=len(selected),accepted={k:sum(r["scores"][k]>=limit for r in selected)
                                                        for k,limit in cut.items()})
    return totals


def run(media,fit,out):
    texture.setup()
    start=time.perf_counter()
    before=receipt(fit)
    net,cut=texture.restore(fit)
    labels={k:m.read(ROOT/(k+"-items.csv")) for k in CASES}
    expected,a,b,disputes=dense.extra_readings(sum(labels.values(),[]),dense.STUDY)
    if disputes:
        raise ValueError("Label disagreement")
    extra={key:m.consensus(a[key],b[key],None)[1] for key in expected}
    assigned={r["case"]:r["candidate"] for r in m.read(full.HERE/"scores"/"links.csv")
              if r["variant"]=="native" and r["five_point"]=="1"}
    if set(assigned)!=set(load(full.HERE/"scores"/"sensitivity.json")["cases"]["native"]["primary"]):
        raise ValueError("Unaligned candidates")
    rows=[]
    for k,(end,_) in CASES.items():
        video,_=inputs(media,k)
        tracks={r["item_id"]:r for r in m.verified(full.HERE/"native",k)["tracks"]}
        request,pairs=samples(labels[k],assigned,tracks,extra)
        chips=extract(video,request,end)
        # The triplet API expects a third input. Repeat the query and ignore its duplicate.
        data=np.array([[chips[i,u],chips[j,v],chips[j,v]] for group,i,j,u,v in pairs])
        scores=texture.scores(net,data)
        for index,(group,i,j,u,v) in enumerate(pairs):
            rows.append(dict(recording=k,group=group,case=i,other=j,first=u,last=v,
                        scores={name:float(values[index,0]) for name,values in scores.items()}))
        del chips,data
    if before!=receipt(fit):
        raise ValueError("Inputs changed")
    totals=summarize(rows,cut)
    write(out,dict(totals=totals,rows=rows,cut=cut,receipt=before,elapsed_s=time.perf_counter()-start,
                   peak_bytes=memory(),research_only=True,release=False,staff=None,placement=None))
    print(totals)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
