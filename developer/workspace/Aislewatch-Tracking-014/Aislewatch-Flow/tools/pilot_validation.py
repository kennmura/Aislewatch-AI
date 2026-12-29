"""Deterministic engineering challenges. No synthetic observation counts toward release."""
from .pilot_train import pattern,HERE
from edge.pilot import Engine
from .pilot_score import binary
from .pilot_regression import write
import cv2,numpy as np,json,time,sys
from pathlib import Path

def fixture(site,case):
    rng=np.random.default_rng(1000*site+case)
    stock=pattern(rng,1,site)
    size=int(rng.integers(18,39))
    stock=cv2.resize(stock,(size,size))
    hand=cv2.resize(pattern(rng,2,site),(20,18))
    bg=np.full((360,640,3),tuple(map(int,rng.integers(36,95,3))),np.uint8)
    for side in [38,490]:
        for y in (40,155,217):
            for x in range(side,side+117,31):
                bg[y:y+26,x:x+26]=cv2.resize(pattern(rng,1,site),(26,26))
    x0=64+site%7*9
    y0=91+site%4*6
    ends=[(507,103),(144,200),(310,267),(254,54),(x0,y0),(x0,y0),(x0,y0),(x0,y0)]
    x1,y1=ends[case]
    for i in range(36):
        im=bg.copy()
        u=np.clip((i-9)/13,0,1)
        x,y=int(round(x0+(x1-x0)*u)),int(round(y0+(y1-y0)*u))
        if case==7:
            # Incoming product left on shelf.
            x=int(x0+(1-u)*(300-x0))
        im[y:y+size,x:x+size]=stock
        if case in (0,1,2,3,4,7):
            hx=x+size+(max(0,8-i)*9 if i<9 else 0)+(max(0,i-23)*10 if case!=3 else 0)
            hy=y+size//3
            if hx+20<640:im[hy:hy+18,hx:hx+20]=hand
        if case==5:
            j=round(270*u)
            im[0:240,j:j+36]=(130,133,85)
        if case==6:
            j=round(230*u)
            cv2.rectangle(im,(j,0),(j+24,330),(170,150,130),3)
        yield i/12,im

def sweep(out,split='val'):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    if split not in ('val','calibration'):raise ValueError("Development only")
    groups=json.loads((HERE/"pilot_plan.json").read_text())['fixtures'][split]
    cv2.setNumThreads(1)
    table=[];summary=[]
    opts={'geometry':dict(learned=False),'temporal':dict(learned=True),'single_crop':dict(aggregate=False),
          'legacy_size':dict(width=320,rate=5)}
    if split=='calibration':
        opts={f"threshold_{m}":dict(minimum=m) for m in (.25,.35,.45,.55)}
    for k,opt in opts.items():
        for site in groups:
            for case in range(8):
                e=Engine({"A":[.05,.08,.27,.60],"B":[.74,.08,.25,.60]},[.35,.70,.35,.29],**opt)
                next_t=0.
                for t,frame in fixture(site,case):
                    if t+1e-6<next_t:continue
                    next_t+=1/e.rate
                    e.step(t,frame)
                result=e.finish(3.)
                pickups=[i for i in result['events'] if i['kind']=='pickup']
                resolved=[i['destination'] for i in result['events'] if i['kind'] in ('shelf','basket','cart')]
                expected=['B','A','basket'][case] if case<3 else None
                table.append(dict(variant=k,group=site,case=case,yes=int(case<4),pickup=len(pickups),
                    expected=expected,resolutions='|'.join(resolved),correct_step=int(expected is not None and resolved==[expected] and len(pickups)==1),
                    wrong_closures=sum(d!=expected for d in resolved),p95=result['p95_processing_ms']))
        r=[s for s in table if s['variant']==k]
        counts=[sum(x['yes']==i and bool(x['pickup'])==j for x in r) for i,j in [(1,1),(1,0),(0,1),(0,0)]]
        row=dict(variant=k,**binary(*counts),expected_releases=sum(x['expected']!=None for x in r),right_zone=sum(x['correct_step'] for x in r),
                wrong_closures=sum(x['wrong_closures'] for x in r),p95_ms_max=max(x['p95'] for x in r))
        summary.append(row);print(split,k,counts,row["right_zone"],flush=True)
    write(out/(split+'.csv'),table)
    (out/(split+'.json')).write_text(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':sweep(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'val')
