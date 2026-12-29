"""Two direction dynamic programming over complete visible paths. No skipped frames."""
import numpy as np
from gr28.tracks import overlap,summarize

def transitions(left,right):
    a=np.asarray([d[:7] for d in left],float)
    b=np.asarray([d[:7] for d in right],float)
    dist=np.linalg.norm(a[:,None,:2]-b[None,:,:2],axis=2)
    scale=np.sqrt(a[:,2]*a[:,3])[:,None]+np.sqrt(b[:,2]*b[:,3])[None,:]
    shape=np.abs(np.log(a[:,None,2:4]/b[None,:,2:4])).sum(2)
    color=np.linalg.norm((a[:,None,4:7]-b[None,:,4:7])*[.5,1,1],axis=2)
    score=dist/(9+.225*scale)+color/24+shape*.62
    return np.where((score<3)&(dist<=52)&(shape<=2)&(color<=45),score,np.inf)

def plan(layers):
    sums=np.zeros(len(layers[-1]))
    next_id=[]
    for i in range(len(layers)-2,-1,-1):
        cost=transitions(layers[i],layers[i+1])+sums[None,:]
        winner=cost.argmin(1)
        sums=cost.min(1)
        cost[np.arange(len(winner)),winner]=np.inf
        second=cost.min(1)
        veto=second<=sums+.12
        next_id.append((winner,veto))
    return sums,next_id[::-1]

def paths(layers,strict=True):
    if len(layers)<7 or any(not row for row in layers):return []
    mid=len(layers)//2
    back,left=plan(layers[mid::-1])
    forth,right=plan(layers[mid:])
    candidates=[]
    for seed in np.flatnonzero(np.isfinite(back+forth)):
        sides=[]; ambiguous=False
        for links in [left,right]:
            j=seed; indices=[]
            for winner,veto in links:
                ambiguous=ambiguous or bool(veto[j])
                j=winner[j]
                indices.append(int(j))
            sides.append(indices)
        indices=sides[0][::-1]+[int(seed)]+sides[1]
        seq=[(t,row[ix]) for t,(row,ix) in enumerate(zip(layers,indices))]
        tr=summarize(seq,len(layers))
        if tr is None:continue
        tr.update(cost=float(back[seed]+forth[seed]),ambiguous=ambiguous)
        candidates.append((tr,indices))
    keep=[]
    for k,(tr,ids) in enumerate(candidates):
        rival=any(any(a==b for a,b in zip(ids,other)) for j,(_,other) in enumerate(candidates) if j!=k)
        tr['shared']=rival
        if not strict or not (rival or tr['ambiguous']):keep.append(tr)
    return keep

def fused(color,edges):
    masked=list(color)
    for tag in edges:
        if not any(overlap(tag[8],d[8])>.6 for d in masked):
            masked.append(tag)
    return masked
