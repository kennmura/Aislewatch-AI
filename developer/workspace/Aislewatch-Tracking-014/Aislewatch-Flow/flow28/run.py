"""Read first-box assisted seeds from a separate manifest. Keep automatic calls isolated."""
from pathlib import Path
import time,sys,psutil,cv2 as cv
from gr28.learn import sha,read,save,choice
from gr28.tracks import sample
from .motion import query,seeds,trace

def decode(path,digest):
    if sha(path)!=digest: raise ValueError('source changed')
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG)
    out=[]
    try:
        while True:
            ok,im=cap.read()
            if not ok: break
            if im.shape!=(800,1280,3) or abs(cap.get(cv.CAP_PROP_POS_MSEC)-50*len(out))>=1: raise ValueError('clock')
            out.append(cv.resize(im,(320,200),interpolation=cv.INTER_AREA))
    finally: cap.release()
    if len(out)!=120 or sha(path)!=digest: raise ValueError('incomplete')
    return out

def study(frames,starts,models,indices):
    auto=seeds(frames[0])
    # The grid has no interaction between tracks. Appended queries have no role in automatic selection.
    rows=trace(frames,auto+starts,indices)
    proposals=[t['track'] for t in rows[:len(auto)] if t['track'] is not None]
    return dict(ranking=choice(models,proposals),proposals=proposals,assisted=rows[len(auto):],
                automatic=[{k:t[k] for k in ['initial','last','reason']} for t in rows[:len(auto)]])

def run(base,folder,downloads):
    if any((folder/p).exists() for p in ('frozen.json','partial.jsonl')): raise FileExistsError('do not replace')
    cv.setNumThreads(1)
    start=time.perf_counter()
    manifest=read(base/'inputs.json')
    if sha(base/'fit2/model.json')!='270ae167822afd64c9f0b878144cb9290a24dc956f0d6355a841b7c7d974a4a4': raise ValueError('weight mismatch')
    fit=read(base/'fit2/model.json')
    init=read(folder/'initial.json')
    data=dict(code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},plan=sha(folder/'PLAN.md'),
              inputs=sha(base/'inputs.json'),first=sha(folder/'initial.json'),cases={},release=False,model=sha(base/'fit2/model.json'))
    with (folder/'partial.jsonl').open('x') as journal:
        for key,digest in manifest['sha256'].items():
            frames=decode(downloads/(key+'.mp4'),digest)
            starts=[query([x/4 for x in box]) for box in init[key]]
            case=dict(digest=digest)
            for step in ('native','sparse'):
                ix=sample(len(frames))
                source=frames if step=='native' else [frames[j] for j in ix]
                case[step]=study(source,starts,fit,ix if step=='native' else list(range(len(ix))))
            data['cases'][key]=case
            print(key,len(case['native']['automatic']),round(time.perf_counter()-start,1),flush=True)
            import json
            print(json.dumps({key:case},allow_nan=False),file=journal,flush=True)
    data.update(seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset)
    save(folder/'frozen.json',data)
    print(sha(folder/'frozen.json'))

if __name__=='__main__': run(*map(Path,sys.argv[1:]))
