"""Earlier generated development challenges plus a separate held-apart engineering suite."""
import cv2 as cv
from tools.pilot_validation import fixture
from .engine import Engine
from .placement16 import Zone
import json,sys
from pathlib import Path
def synthetic(site,case,neural=False):
    zones=[Zone('A','shelf',(.05,.08,.32,.68)),Zone('B','shelf',(.74,.08,.99,.68)),Zone('basket','basket',(.35,.70,.70,.99))]
    e=Engine(zones,neural=neural)
    for t,frame in fixture(site,case):e.step(t,frame)
    return e.result()
def compare(sites,path,neural=False):
    rows=[]
    for s in sites:
        for k in range(8):
            r=synthetic(s,k,neural)
            tr=r['tracks']
            expect=['B','A','basket'][k] if k<3 else None
            outputs=[x['placement']['destination'] for x in tr if x['placement']['destination']]
            row=dict(site=s,case=k,positive=k<4,expected=expect,detected=len(tr),placements=outputs,
                     successful=bool(expect and outputs==[expect] and len(tr)==1),started=r['started'],pairs=r['stats'].get('candidate_pairs',0))
            rows.append(row)
            print(s,k,r['started'],len(tr),outputs,flush=True)
    if path:Path(path).write_text(json.dumps(rows,indent=2))
    return rows
if __name__=='__main__':
    cv.setNumThreads(1)
    compare([int(s) for s in sys.argv[2].split(',')],sys.argv[1])
