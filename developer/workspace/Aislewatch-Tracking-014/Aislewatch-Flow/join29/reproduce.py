"""Refit in memory from disjoint generated controls and compare the frozen validation."""
from gr28.learn import read,sha
from gr28.score import require
from .prepare import fixture,BASE,G,P
from . import study as j
from extent29 import study as e
def refit():
    j.cv.setNumThreads(1)
    learn,v,w=fixture()
    require(sha(G/'fit3/model.json')==read(P/'freeze.json')['models'][1])
    ctl=read(G/'fit3/model.json')['learned']
    jd=read(BASE/'study.json')
    m=j.train(learn)
    require(m==read(BASE/'model.json') and j.probes(m)==read(BASE/'predictions.json'))
    require([j.evaluate(m,c,ctl) for c in (v,w)]==jd['validation'])
    print('Exact motion refit, validation and numerical replay',m['n'],flush=True)
    ed=read(e.D/'study.json')
    n=e.fit(learn)
    require(n==read(e.D/'model.json') and e.observe(n)==read(e.D/'predictions.json'))
    require([e.validate(c,n,ctl) for c in (v,w)]==ed['validation'])
    print('Exact extent refit, validation and numerical replay',n['rows'],flush=True)
if __name__=='__main__':refit()
