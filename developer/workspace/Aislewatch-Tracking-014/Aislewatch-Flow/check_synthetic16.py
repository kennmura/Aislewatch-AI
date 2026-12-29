"""Check the merchandise boxes against known simulated positions, after replay."""
import csv,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from aisle16.simulation import synthetic
from aisle16.history import as_size
from aisle16.follow import iou
from tools.pilot_train import pattern
from tools.pilot_regression import write
import cv2 as cv
import numpy as np
def score(z):
    site,k=z
    # Inference never gets any of the geometry below.
    res=synthetic(site,k)
    rng=np.random.default_rng(site*1000+k)
    pattern(rng,1,site)
    size=int(rng.integers(18,39))
    x,y=64+site%7*9,91+site%4*6
    a,b=[(507,103),(144,200),(310,267),(254,54),(x,y),(x,y),(x,y),(x,y)][k]
    expected=['B','A','basket'][k] if k<3 else None
    tr=res['tracks']
    best=0.
    correct=False
    for r in tr:
        scores=[]
        for frame in [9,16,22]:
            u=(frame-9)/13
            ref=(round(x+u*(a-x))/640,round(y+u*(b-y))/360,size/640,size/360)
            val=max([iou(as_size(p[1:5]),ref) for p in r['points'] if p[1]!=None and round(p[0]*12)==frame] or [0.])
            scores.append(val)
        best=max(best,min(scores))
        if expected and min(scores)>=.3 and r['placement']['destination']==expected and len(tr)==1:
            correct=True
    return dict(group=site,case=k,detected=len(tr),expected=expected,best_three_anchor_iou=round(best,5) if k<4 else '',complete=int(correct) if expected else '')
if __name__=='__main__':
    cv.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:rows=list(pool.map(score,[(s,i) for s in range(50,70) for i in range(8)]))
    write(Path(sys.argv[1]),rows)
