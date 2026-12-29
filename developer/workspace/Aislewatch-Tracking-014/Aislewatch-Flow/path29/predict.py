"""No labels or prompts accepted. Parse only the selected pinned recordings."""
import sys,time,psutil,json
import cv2 as cv
from pathlib import Path
from gr28.tracks import sample,proposals,blobs
from gr28.edges import additional,regions
from gr28.learn import read,save,sha,choice
from .graph import paths,fused

def load_video(path,digest,n,geometry):
    if path.is_symlink() or path.stat().st_size>2100000 or sha(path)!=digest:
        raise ValueError('manifest mismatch')
    indices=sample(n) if n==120 else [int(i*(n-1)/40+.5) for i in range(41)]
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG)
    seen=0; frames=[]
    try:
        while True:
            ok,im=cap.read()
            if not ok:break
            if im.shape[:2]!=geometry or abs(cap.get(cv.CAP_PROP_POS_MSEC)-seen*50)>.99:
                raise ValueError('clock or geometry')
            if seen in indices:frames.append(cv.resize(im,(320,200),interpolation=cv.INTER_AREA))
            seen+=1
    finally: cap.release()
    if seen!=n or len(frames)!=41 or sha(path)!=digest: raise ValueError('incomplete input')
    return frames,indices

def propose(frames):
    color=[blobs(im) for im in frames]
    both=[fused(p,regions(im)) for p,im in zip(color,frames)]
    base=proposals(frames)
    arms={'color':base,'combined':base+additional(frames)}
    for source,obs in [('single',color),('multi',both)]:
        all_paths=paths(obs,False)
        arms[source+'_raw']=all_paths
        arms[source+'_unique']=[tr for tr in all_paths if not tr['ambiguous'] and not tr['shared']]
    return arms

def make(folder,downloads):
    cv.setNumThreads(1)
    start=time.perf_counter()
    base=folder.parent/'gr28'
    manifest=read(base/'inputs.json')['sha256']; item=read(folder/'g1.json')
    if item['sha256'] in set(manifest.values())|set((folder.parents[1]/'excluded-sha256.txt').read_text().split()):
        raise ValueError('exact duplicate')
    ids={**manifest,'g1':item['sha256']}
    if len(set(ids.values()))!=12: raise ValueError('inventory')
    model=base/'fit2/model.json'; refit=base/'fit3/model.json'
    if sha(model)!='270ae167822afd64c9f0b878144cb9290a24dc956f0d6355a841b7c7d974a4a4' or sha(refit)!='384cdb72669ec20c6df5eaf500e4e490b05e8da1a47227c5fbaa84fd16c314d4':raise ValueError('weights')
    models={'B':read(model)['learned'],'C':read(refit)['learned']}
    old=read(base/'frozen.json'); previous=read(base/'fit3/pred-refit.json')
    if sha(base/'frozen.json')!='248b288f1e4f2a025ec3a3e28bf5a173c92778e8f923144f1d102e670cc74afd' or sha(base/'fit3/pred-refit.json')!='5c13961f43dc43a2da9c2f22c031b2ab4663ba61d9b76b9ebc049d7e12e3fd2f':raise ValueError('control')
    meta=dict(models=[sha(model),sha(refit)],plan=sha(folder/'PLAN.md'),g1=sha(folder/'g1.json'),library=sha(base/'inputs.json'),
              code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},qualified=False,inputs=ids)
    out=folder/'records';out.mkdir(exist_ok=False)
    for k,d in ids.items():
        small=k=='g1'
        path=downloads/('episode_000000.mp4' if small else k+'.mp4')
        frames,indices=load_video(path,d,111 if small else 120,(480,640) if small else (800,1280))
        branches=propose(frames)
        if not small:
            if branches['color']!=old['cases'][k]['proposals'] or branches['combined']!=previous['cases'][k]['proposals']:
                raise ValueError('baseline drift')
        row=dict(source=d,indices=indices,size=[640,480] if small else [1280,800],arms={})
        for name,tracks in branches.items():
            rankings=choice(models,tracks)
            # Keep full paths for selected records, all measured positions for alternatives.
            row['arms'][name]=dict(ranking=rankings,proposals=[dict(f=t['features'],rule=t['rule'],full=t['complete'],
                ambiguity=t.get('ambiguous'),shared=t.get('shared'),boxes=t['boxes'][::5]) for t in tracks])
        save(out/(k+'.json'),row)
        print(k,[len(a) for a in branches.values()],round(time.perf_counter()-start,1),flush=True)
        del frames
    meta.update(receipts={k:sha(out/(k+'.json')) for k in ids},seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset)
    save(folder/'freeze.json',meta)
if __name__=='__main__':make(*map(Path,sys.argv[1:]))
