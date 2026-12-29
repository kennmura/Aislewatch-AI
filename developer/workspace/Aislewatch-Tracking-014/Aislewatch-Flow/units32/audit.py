"""Competition by immutable proposals, no images, annotations or inferred stock count."""
from pathlib import Path
import sys
from gr28.learn import sha,read,save,choice
from gr28.score import require
from gr28.tracks import overlap
from join29.prepare import P,G,ROOT,BASE,old,validate
from .check import conflicts,review
D=ROOT/'units32'

def report():
    meta=read(P/'freeze.json')
    path=G/'fit3/model.json'
    require(sha(path)==meta['models'][1])
    m=read(path)['learned']
    out={}
    for k,ts in {**old(),'g1':read(BASE/'g1.json')['proposals']}.items():
        validate(k,ts)
        r=choice({'C':m},ts)['C']
        require(r==read(P/'records'/(k+'.json'))['arms']['combined']['ranking']['C'])
        passing=[j for j,v in enumerate(r['scores']) if v>=.5]
        usable=[j for j in passing if ts[j]['complete']]
        joint=[tuple(ts[j]['boxes'][i] for j in usable) for i in range(41)]
        reason=conflicts(joint)
        counts=[sum(overlap(x,y)>0 for x,y in zip(ts[a]['boxes'],ts[b]['boxes'])) for a in usable for b in usable if a<b]
        # No independent frame-by-frame inventory and no calibrated store destinations.
        require(review([],None,None,enabled=True).state=='unresolved')
        out[k]=dict(source=meta['inputs'][k],earlier_pick=r['pick'],above=passing,all_positions=usable,
            conflict=reason,pair_intersections=counts,inventory=None,placement=None)
    require(len(out)==12)
    return dict(rows=out,clips=len(out),at_least_one=sum(bool(z['above']) for z in out.values()),
        ambiguous=sum(z['conflict'] is not None for z in out.values()),commercial=False,raw_video_access=False,code=sha(__file__))

if __name__=='__main__':
    r=report()
    if sys.argv[1:]==['--verify']:require(read(D/'audit.json')==r)
    elif sys.argv[1:]==['--record']:save(D/'audit.json',r)
    else:raise SystemExit(2)
    print('archived',r['clips'],'support',r['at_least_one'],'visible competition',r['ambiguous'])
    print(r['rows']['g1'])
