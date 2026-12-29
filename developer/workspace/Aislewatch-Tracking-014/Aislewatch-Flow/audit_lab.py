from release16 import audit
from lab16 import ROOT,Zone,read,digest
from pathlib import Path
import cv2 as cv,sys,json
from concurrent.futures import ThreadPoolExecutor
def check(r):
    src=Path(sys.argv[1])/r['file']
    if digest(src)!=r['sha256']:raise ValueError('Wrong media')
    t=json.loads((Path(sys.argv[2])/(r['case']+'.json')).read_text())
    z=[Zone('workbench','shelf',(.05,.65,.95,1.))]
    return dict(case=r['case'],audit=audit(src,[t],z),base=t['placement'])
if __name__=='__main__':
    cv.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:data=list(pool.map(check,read(Path(sys.argv[4]) if len(sys.argv)>4 else ROOT/'lab_tracks.csv')))
    Path(sys.argv[3]).write_text(json.dumps(data,indent=2))
    for d in data:print(d['case'],[(a['kind'],a['seconds']) for a in d['audit']])
