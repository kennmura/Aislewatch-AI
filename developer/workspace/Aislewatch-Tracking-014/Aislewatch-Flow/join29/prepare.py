"""Recover the existing G1 local proposals exactly. Does not score or read labels."""
from pathlib import Path
from gr28.learn import save,read,sha
from path29.predict import load_video
from gr28.tracks import proposals
from gr28.edges import additional
from gr28.score import require
from gr28.combined import join
from gr28.refit import split
ROOT=Path(__file__).resolve().parents[5]/'release/runs'
BASE=ROOT/'join29'
G=ROOT/'gr28'
P=ROOT/'path29'

def fixture():
    common=[]
    for d in ['fit1','fit2']:
        f=G/d/'fixtures.json'
        require(sha(f)==read(G/d/'fit.json')['fixtures'])
        common+=read(f)
    edges=[]
    for d,h in zip(['simple','varied'],read(G/'fit3/fit.json')['inputs']):
        f=G/'fit3'/(d+'.json')
        require(sha(f)==h)
        edges+=read(f)
    return split(join(common,edges))

def old():
    parent=G/'fit3/pred-refit.json'
    require(sha(parent)=='5c13961f43dc43a2da9c2f22c031b2ab4663ba61d9b76b9ebc049d7e12e3fd2f')
    return {k:v['proposals'] for k,v in read(parent)['cases'].items()}

def validate(k,ts):
    f=P/'records'/(k+'.json')
    require(read(P/'freeze.json')['receipts'][k]==sha(f))
    require(read(f)['arms']['combined']['proposals']==[
        dict(f=t['features'],rule=t['rule'],full=t['complete'],ambiguity=None,shared=None,boxes=t['boxes'][::5]) for t in ts])
    require(all(t['complete']==(len(t['boxes'])==41 and all(t['boxes'])) for t in ts))

if __name__=='__main__':
    f=Path.home()/'Downloads/episode_000000.mp4'
    digest=read(P/'freeze.json')['inputs']['g1']
    frames,indices=load_video(f,digest,111,(480,640))
    tracks=proposals(frames)+additional(frames)
    validate('g1',tracks)
    for k,v in old().items():validate(k,v)
    save(BASE/'g1.json',dict(source=digest,proposals=tracks,indices=indices))
    print('reproduced',len(old())+1,'controls',len(tracks),'G1 proposals')
