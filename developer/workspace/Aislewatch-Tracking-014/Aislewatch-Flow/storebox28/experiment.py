"""Numerical overlay advisory controls, freshly generated in an isolated temporary directory."""
from .replay import make,frames,require,ZONE
from .area import assess
from .sweep import divide
from gr28.learn import sha,read,save
from pathlib import Path
import sys,tempfile

def experiment(folder):
    previous=read(folder/'evidence.json')
    results=[]
    for row in previous['cases']:
        with tempfile.TemporaryDirectory() as tmp:
            clip=make(Path(tmp),row['scene'],row['codec'])
            exact=sha(clip)==row['sha256']
            require(assess(frames(clip),ZONE,20,4)==row['advisory'])
            result=assess(frames(clip),divide(ZONE),20,4)
            status=dict(scene=row['scene'],codec=row['codec'],same_digest=exact,advisory=result)
            if row['scene']=='moving':
                first=[img for ts,img in frames(clip) if ts<1]
                require(len(first)==20)
                status['loop']=assess(((i/20,first[i%20]) for i in range(80)),divide(ZONE),20,4)
            results.append(status)
            print(row['scene'],row['codec'],exact,result['state'],status.get('loop',{}).get('state'),flush=True)
    save(folder/'sweep.json',dict(cases=results,release=False,source=sha(folder/'evidence.json')))
if __name__=='__main__':experiment(Path(sys.argv[1]))
