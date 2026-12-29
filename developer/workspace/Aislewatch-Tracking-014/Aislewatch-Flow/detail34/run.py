"""Single-factor follow-up. Each recording starts with a fresh detector."""
import sys,time,cv2 as cv
from arms34 import study
from arms34.track import evaluate
from .local import Local
from pathlib import Path
from gr28.learn import read,save,sha
D=study.U/'detail34'
def run():
    cv.setNumThreads(1)
    data={}
    for k in ('merl1','merl10'):
        st=time.perf_counter()
        file,n,events=study.source(k)
        detector=Local()
        r=evaluate(study.decode(file,n),events,study.model(),detector)
        data[k]=dict(arms=r,n=n,sha256=sha(file),peak=detector.peak,extra=detector.added)
        print(k,'seconds',time.perf_counter()-st,'added',detector.added,'peak',detector.peak,flush=True)
    return dict(clips=data,hashes=study.inventory(),code=sha(__file__),local=sha(Path(__file__).with_name('local.py')),plan=sha(D/'PLAN.md'),
                human=False,training=False,qualification=False)
def verify(obj):
    study.verify(obj)
    study.need(obj['code']==sha(__file__) and obj['local']==sha(Path(__file__).with_name('local.py')) and obj['plan']==sha(D/'PLAN.md'))
    base=read(study.D/'results.json')
    study.verify(base)
    study.show(obj['clips'])
    for k,v in obj['clips'].items():
        study.need(v['peak']<=24 and v['extra']<=v['n']*24)
        for key,row in v['arms']['A']['paths'].items():
            old=base['clips'][k]['arms']['A']['paths'][key]
            study.need(set(row['misses'])<=set(old['misses']))
            print(key,'coverage and single path delta',row['covered']-old['covered'],row['best']-old['best'])
if __name__=='__main__':
    if sys.argv[1:]==['--record']:
        obj=run()
        verify(obj)
        save(D/'results.json',obj)
    elif sys.argv[1:]==['--verify']:verify(read(D/'results.json'))
    else:raise SystemExit(2)
