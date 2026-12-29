"""Run on the fixed public engineering corpus. No annotation access or model fit."""
from pathlib import Path
import sys, time, psutil
import cv2 as cv
from .tracks import sample,proposals
from .learn import read,sha,save,choice

def process(path,digest):
    if sha(path)!=digest: raise ValueError('content mismatch')
    reader=cv.VideoCapture(str(path),cv.CAP_FFMPEG)
    stamps=[]; frames=[]
    try:
        if reader.get(cv.CAP_PROP_FPS)!=20 or reader.get(cv.CAP_PROP_FRAME_COUNT)!=120:
            raise ValueError('unexpected format')
        while True:
            ok,im=reader.read()
            if not ok: break
            if im.shape!=(800,1280,3): raise ValueError('wrong geometry')
            if len(stamps) in sample(120):
                frames.append(cv.resize(im,(320,200),interpolation=cv.INTER_AREA))
            at=reader.get(cv.CAP_PROP_POS_MSEC)
            if not abs(at-50*len(stamps))<1: raise ValueError(f'clock mismatch {at} at {len(stamps)}')
            stamps.append(at)
    finally: reader.release()
    if len(stamps)!=120 or len(frames)!=41 or sha(path)!=digest:
        raise ValueError('changed or incomplete sequence')
    return frames,stamps

def predict(base,data,dest):
    cv.setNumThreads(1)
    start=time.perf_counter()
    ids=read(base/'inputs.json')['sha256']
    exclude=set((base.parent.parent/'excluded-sha256.txt').read_text().lower().split())
    if len(set(ids.values()))!=11 or len(ids)!=11 or set(ids.values())&exclude:
        raise ValueError('duplicate or changed inventory')
    fit=read(base/'fit1/fit.json')
    if sha(base/'fit1/model.json')!=fit['model']: raise ValueError('model mismatch')
    for name,digest in fit['code'].items():
        if sha(Path(__file__).with_name(name))!=digest: raise ValueError('source mismatch')
    if dest.exists(): raise FileExistsError(dest)
    arms=read(base/'fit1/model.json')
    receipt={'model':fit['model'],'inputs':sha(base/'inputs.json'),'plan':sha(base/'PLAN.md'),'predict':sha(__file__),
             'excluded':sha(base.parent.parent/'excluded-sha256.txt'),'indices':sample(120),'cases':{},'commercial_release':False}
    for key,digest in ids.items():
        frames,stamps=process(data/(key+'.mp4'),digest)
        props=proposals(frames)
        receipt['cases'][key]={'stamps':stamps,'digest':digest,'proposals':props,'ranking':choice(arms,props)}
        print(key,len(props),round(time.perf_counter()-start,2),flush=True)
    receipt.update(seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset)
    save(dest,receipt)
    print(sha(dest))
if __name__=='__main__': predict(*map(Path,sys.argv[1:]))
