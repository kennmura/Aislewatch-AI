"""Incremental research proposal ranking after an authorized three-arm comparison.

No model is persisted. Changed or withdrawn sources cannot be subtracted from stale
global weights incorrectly, because each short clip owns an independent contribution.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2 as cv
from .authority import identifier,setup,open_snapshot,APP,EXCLUSION
from .labels import pixels,evaluate_review,digest
from release.intake.gate import require

SIZE=21

def evidence(records):
    # Bind review, lineage and comparison code, excluding any train labels or data.
    from arms34.study import inventory
    proof={}
    for row,review,doc,path in records:
        if row['split']=='val':
            outputs=evaluate_review(doc,pixels(path,doc['video']))
            proof[row['video_id']]=dict(site=row['store_id'],session=row['session_id'],source=row['sha256'],
                label=review['label_sha256'],agreement=review['agreement_sha256'],result=outputs)
    require(bool(proof),'no_comparison')
    program={p.name:digest(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')}
    return dict(schema='research-comparison.v1',results=proof,code=inventory(),adapter=program,
               excluded=EXCLUSION,qualification=False,alerts=False)

def describe(lab,box):
    x,y,r,b=box
    w,h=r-x,b-y
    core=lab[y:b,x:r]
    mu,sd=cv.meanStdDev(core)
    outer=lab[max(0,y-2):b+2,max(0,x-2):r+2]
    diff=(mu.ravel()-np.array(cv.mean(outer)[:3]))/64
    mean=(mu.ravel()-128)/128
    spread=sd.ravel()/64
    ratios=np.array([w/320,h/200,np.log(w/h),np.sqrt(w*h)/80.])
    result=np.r_[1.,mean,spread,diff,abs(diff),ratios,ratios**2]
    require(result.size==SIZE and np.isfinite(result).all(),'nonfinite_descriptor')
    return result

def samples(doc,frames):
    from arms34.track import scale,detect,extractor,overlap
    engine=extractor()
    v=doc['video']
    truth=defaultdict(list);omit=set()
    for tr in doc['tracks']:
        for m in tr['marks']:
            t=m['frame']
            if m['box'] is None:omit.add(t)
            else:truth[t].append(scale(m['box'],v['width'],v['height']))
    for t,im in enumerate(frames):
        if t in omit or t not in truth:continue
        lab,boxes=detect(engine,im)
        boxes=sorted(set(map(tuple,boxes)))
        if not boxes:
            yield np.empty((0,SIZE)),np.empty(0)
            continue
        yield (np.stack([describe(lab,b) for b in boxes]),
               np.array([max(overlap(b,q) for q in truth[t]) for b in boxes]))

def _contribution(doc,path):
    gram=np.zeros((SIZE,SIZE))
    rhs=np.zeros(SIZE)
    total=positive=negative=0
    for x,y in samples(doc,pixels(path,doc['video'])):
        target=(y>=.30)
        for c in (0,1):
            rows=x[target] if c else x[y<.05]
            if not len(rows):continue
            gram+=rows.T@rows/len(rows)
            if c:rhs+=rows.mean(axis=0)
        total+=1;positive+=int(target.sum());negative+=int((y<.05).sum())
    require(total and positive and negative,'no_supported_positive_or_background')
    return gram/total,rhs/total

def _assess(weights,records):
    results=[]
    for r,_,doc,path in records:
        if r['split']!='val':continue
        total=hit=available=0
        for x,y in samples(doc,pixels(path,doc['video'])):
            total+=1
            if len(y):
                hit+=int(y[np.argmax(x@weights)]>=.30)
                available+=int(max(y)>=.30)
        require(total,'no_visible_validation')
        results.append(dict(site=r['store_id'],frames=total,top_one=hit,available=available))
    return results

def _identity(r,e):
    # The daily receipt is renewed separately. A corrected label or changed grant
    # invalidates the old contribution even if the video is byte-identical.
    return identifier([r['sha256'],r['source_sha256'],r['family_id'],r['permission_sha256'],
                       r['clearance_sha256'],e,digest(Path(__file__).read_bytes())])

class Session:
    """Single local process only. Drop all state after any failed recheck."""
    def __init__(self):
        self._parts={}
    def forget(self):
        self._parts.clear()
    def run(self,folder,*,fit=False):
        require(type(fit) is bool,'boolean_fit')
        setup()
        cv.setNumThreads(1)
        try:
            grant,items,binding=open_snapshot(folder,fit)
            def recheck():
                require(open_snapshot(folder,fit,full=False)[2]==binding,'authority_changed')
            report=evidence(items)
            result=dict(comparison_sha256=identifier(report),comparison=report,trained=False,qualification=False)
            recheck()
            if not fit:
                self.forget()
                return result
            require(grant['approved_fit'] is True and grant['comparison_sha256']==result['comparison_sha256'],'complete_prior_comparison_required')
            parts={};reused=0
            for r,e,doc,path in items:
                if r['split']!='train':continue
                require(doc['training_consent'] is True and e['training'] is True and r['training']=='yes','explicit_grant_required')
                key=_identity(r,e)
                require(key not in parts,'duplicate_contribution')
                if key in self._parts:
                    parts[key]=self._parts[key]
                    reused+=1
                else:
                    recheck()
                    parts[key]=_contribution(doc,path)
            require(bool(parts),'no_training_sources')
            recheck()
            gram=sum(a for a,b in parts.values())
            rhs=sum(b for a,b in parts.values())
            weights=np.linalg.solve(gram+np.eye(SIZE),rhs)
            require(np.isfinite(weights).all(),'invalid_fit')
            validation=_assess(weights,items)
            recheck()
            self._parts=parts
            result.update(trained=True,sources=len(parts),reused=reused,rebuilt=len(parts)-reused,
                ranker_sha256=digest(weights.tobytes()),validation=validation)
            return result
        except BaseException:
            self.forget()
            raise
