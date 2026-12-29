"""Restricted local research. Training uses only explicitly enumerated development inputs."""
import argparse,csv,hashlib,io,json,zipfile,time
from pathlib import Path
import cv2,numpy as np
from edge.pilot_features import KINDS,PHASES,descriptor,temporal,export,infer,MODEL

HERE=Path(__file__).resolve().parent
def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def real_crops(archive,plan,cache):
    if digest(archive)!=plan['real']['archive_sha256']:raise ValueError("Unapproved training archive")
    labels=list(csv.DictReader((HERE/'pilot_boxes.csv').open()))
    co=[]
    with zipfile.ZipFile(archive) as z:
        key=next(k for k in z.namelist() if k.endswith('/Test-Results/Video-Index.csv'))
        files={r['path']:r for r in csv.DictReader(io.StringIO(z.read(key).decode('utf-8-sig')))}
        for id in sorted({int(r["scene"]) for r in labels}):
            file=f'Videos/test/{id:06d}/rank0_video.mp4'
            raw=z.read(key.split("Test-Results/")[0]+file)
            if hashlib.sha256(raw).hexdigest()!=files[file]['packaged_sha256']:raise ValueError("Training copy differs")
            path=cache/f"{id}.mp4"
            path.write_bytes(raw)
            cap=cv2.VideoCapture(str(path))
            try:
                for r in labels:
                    if int(r["scene"])!=id:continue
                    i,cx,cy,x,y,w,h=[int(r[k]) for k in ('frame','cx','cy','x','y','w','h')]
                    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                    ok,im=cap.read()
                    if not ok:raise ValueError("Unreadable training frame")
                    a,b=2*cx-70+x,2*cy-70+y
                    x,y=round(a*im.shape[1]/340),round(b*im.shape[0]/340)
                    crop=im[y:y+round(h*im.shape[0]/340),x:x+round(w*im.shape[1]/340)].copy()
                    co.append((KINDS.index(r["label"]),crop,files[file]['packaged_sha256'],r["frame"]))
            finally:cap.release();path.unlink()
    return co

def pattern(r,kind,site):
    # Randomized schematic development fixtures. Class labels are never in frame.
    color=lambda:tuple(map(int,r.integers(20,240,3)))
    w,h=map(int,r.integers(19,46,2))
    if kind in (3,4,6):w+=24
    im=np.full((h,w,3),color(),np.uint8)
    if kind==0:
        if r.random()<.75:
            for _ in range(7):cv2.line(im,tuple(map(int,r.integers(0,18,2))),(w,h),color(),int(r.integers(1,6)))
    elif kind==1:
        cv2.rectangle(im,(0,0),(w-1,h-1),color(),2)
        cv2.rectangle(im,(w//6,h//4),(w*5//6,h*3//4),color(),-1)
        for i in range(3):cv2.line(im,(w//4,h//3+3*i),(3*w//4,h//3+3*i),color(),1)
    elif kind==2:
        c=color()
        cv2.ellipse(im,(w//2,h//2),(w//3,h//2),0,0,360,c,-1)
        for i in range(4):cv2.line(im,(0,h//4+3*i),(w//2,h//4+3*i),c,2)
    elif kind in (3,4):
        c=color()
        for j in range(4,w,6):cv2.line(im,(j,0),(j,h),c,1)
        for j in range(5,h,6):cv2.line(im,(0,j),(w,j),c,1)
        cv2.rectangle(im,(1,1),(w-2,h-2),c,3)
        if kind==4:cv2.line(im,(0,h-5),(w,h-5),(10,10,10),5)
    elif kind==5:
        cv2.ellipse(im,(w//2,h//3),(w//3,h//4),0,180,360,color(),3)
        cv2.rectangle(im,(2,h//3),(w-3,h-1),color(),-1)
    else:
        cv2.line(im,(w//5,0),(w//5,h),color(),4)
        cv2.line(im,(w-3,0),(w-3,h),color(),5)
        cv2.line(im,(0,0),(w,h),(190,190,190),2)
    return cv2.convertScaleAbs(im,alpha=.78+(site%7)/20,beta=site%13)

def samples(plan,split,real=None):
    features=[];y=[];sizes=[];ph=[];actions=[]
    for site in plan['fixtures'][split]:
        r=np.random.default_rng(plan['seed']+site)
        for _ in range(40):
            for k in range(len(KINDS)):
                im=pattern(r,k,site)
                size=int(r.integers(9,40))
                im=cv2.resize(im,(max(6,int(size*im.shape[1]/im.shape[0])),size))
                im=cv2.convertScaleAbs(im,alpha=float(r.uniform(.68,1.20)),beta=float(r.uniform(-10,10)))
                features.append(descriptor(im));y.append(k);sizes.append(size)
            # Observations: displacement, speed, hand link, shelf, container, stable, visible.
            for act in range(len(PHASES)):
                path=[]
                for i in range(6):
                    moving=act in (1,2) or act in (3,4,5) and i<3
                    d=0 if not act else (i+1)/3 if act==1 else 2+i*.45 if act==2 else 3.0
                    hand=act>0 and (act in (1,2,5) or i<3)
                    base=[d,0.6 if moving else .04,hand,act==0 or (act==1 and i<3) or (act==3 and i>=3),act==4 and i>=3,not moving,1]
                    path.append(np.clip(np.asarray(base,dtype=float)+r.normal(0,.08,7),0,6))
                ph.append(temporal(path));actions.append(act)
    if real:
        r=np.random.default_rng(plan['seed'])
        for k,im,_,_ in real:
            for j in range(20):
                h,w=im.shape[:2]
                a=im[int(h*r.random()*.11):h-int(h*r.random()*.1),int(w*r.random()*.1):]
                a=cv2.convertScaleAbs(a,alpha=float(r.uniform(.78,1.15)),beta=float(r.uniform(-8,8)))
                if j%2:a=cv2.flip(a,1)
                features.append(descriptor(a));y.append(k);sizes.append(min(a.shape[:2]))
    return tuple(map(np.asarray,(features,y,sizes,ph,actions)))

def train(archive,target,out,plan_path=HERE/'pilot_plan.json'):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import confusion_matrix
    from tempfile import TemporaryDirectory
    cv2.setNumThreads(1)
    plan=json.loads(plan_path.read_text())
    ids=sum(plan['fixtures'].values(),[])
    if len(ids)!=len(set(ids)) or plan['test'] or plan['shadow']:raise ValueError("Training process cannot accept test or shadow groups")
    out.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out) as td:real=real_crops(archive,plan,Path(td))
    results=dict(real_sources=sorted(set(t[2] for t in real)),real_crops=len(real),
                 labels=digest(HERE/'pilot_boxes.csv'),plan=digest(plan_path),groups=plan['fixtures'],
                 scope='Synthetic development fixtures and real training crops only. No blind scores.')
    x,y,_,motion,a=samples(plan,'train',real)
    vx,vy,sz,vm,va=samples(plan,'val')
    cx,cy,_,cm,ca=samples(plan,'calibration')
    bank=dict(classes=np.array(KINDS),phases=np.array(PHASES))
    for key,ft,truth,test,expected in [('simple',x[:,:13],y,vx[:,:13],vy),('crop',x,y,vx,vy),('phase',motion,a,vm,va)]:
        t=time.perf_counter()
        forest=ExtraTreesClassifier(n_estimators=32,max_depth=10,min_samples_leaf=2,
                 random_state=plan['seed'],n_jobs=2,class_weight="balanced").fit(ft,truth)
        export(forest,key,bank)
        pred=infer(bank[key],test)
        assert np.max(abs(pred-forest.predict_proba(test)))<.0001
        mat=confusion_matrix(expected,pred.argmax(1))
        results[key]=dict(training_rows=len(ft),validation_rows=len(test),confusion=mat.tolist(),
                          accuracy=float(np.trace(mat)/mat.sum()),seconds=time.perf_counter()-t)
        if key!='phase':
            mask=(sz<16)&(expected==1)
            results[key]['small_crop_recall']=float((pred[mask].argmax(1)==1).mean())
            results[key]['small_product_count']=int(mask.sum())
    # Selection and thresholding never read a regression label or released test set.
    chosen=max(['crop','simple'],key=lambda k:results[k]['accuracy'])
    scores=infer(bank[chosen],cx if chosen=='crop' else cx[:,:13])[:,1]
    cutoffs=[]
    for cut in (.2,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90):
        hit=(scores>=cut)
        cutoffs.append(dict(cut=cut,fp=int(hit[cy!=1].sum()),tp=int(hit[cy==1].sum()),
                            fpr=float(hit[cy!=1].mean()),recall=float(hit[cy==1].mean())))
    best=max([t for t in cutoffs if t['fpr']<.05] or cutoffs,key=lambda t:(t['recall'],-t['fpr'],t['cut']))
    results.update(selected=chosen,calibration=cutoffs,selected_cut=best,
                   calibration_count=len(cy),positive=int((cy==1).sum()))
    bank['cutoff']=np.float32(best['cut']);bank['selected']=np.array(chosen)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.building.npz')
    np.savez_compressed(tmp,**bank);tmp.replace(target)
    results['weights_sha256']=digest(target)
    (out/'training.json').write_text(json.dumps(results,indent=2))
    print(chosen,results[chosen]['accuracy'],best,results['weights_sha256'])
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--target',type=Path,default=MODEL)
    args=p.parse_args()
    train(args.archive,args.target,args.out)
