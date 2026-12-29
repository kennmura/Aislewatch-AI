"""Offline development runner. An evaluation cohort is never mounted by this process."""
import argparse,datetime,hashlib,json,os,subprocess,sys,tempfile,uuid,zipfile
from pathlib import Path
from .pilot_train import digest,HERE,MODEL
from .pilot_seal import code_hash
from .pilot_challenges import audit as policy
from .pilot_regression import KIT,HIST,APP,read

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def dump(p,data):
    tmp=p.with_name('.'+uuid.uuid4().hex[:10]+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8')
    os.replace(tmp,p)

def tree(p):
    return {f.relative_to(p).as_posix():digest(f) for f in sorted(p.rglob("*")) if f.is_file()}

def verified_evidence(root):
    receipt=json.loads((root/'receipt.json').read_text())
    files=tree(root)
    files.pop('receipt.json')
    if receipt['files']!=files:raise ValueError('Evidence was changed. Preserve the original reference.')
    if receipt['code']!=code_hash():raise ValueError('Build changed. Create a new versioned development run with rebuild=true.')
    return receipt

def run(config,resume):
    cfg=json.loads(config.read_text(encoding='utf-8'))
    allowed={'schema','output','provided','archive','media','earlier','rebuild','protocol','offline'}
    if set(cfg)!=allowed or cfg['schema']!=1 or cfg['protocol']!='development' or cfg['offline'] is not True:
        raise ValueError("Only the offline development schema is supported")
    locate=lambda s:(config.parent/Path(cfg[s]).expanduser()).resolve()
    out=locate('output')
    out.mkdir(parents=True,exist_ok=True)
    code=code_hash()
    version=hashlib.sha256((str(code)+digest(config)).encode()).hexdigest()[:16]
    job=out/version
    job.mkdir(exist_ok=True)
    state=job/'state.json'
    if state.exists() and not resume:raise ValueError('Use --resume for this checkpoint')
    journal=json.loads(state.read_text()) if state.exists() else dict(schema=1,code=code,version=version,phases={},
                      decision="NO-GO",consumed_by_development=[],sealed_evaluation="NOT RUN",created=now())
    def stage(name,fn,force=False):
        old=journal['phases'].get(name)
        if not force and old and old.get('status')=='complete':
            path=job/old['directory']
            if path.is_dir() and tree(path)==old['files']:
                print('Verified',name);return path
            raise ValueError("Stage drift. Preserve the old checkpoint and create a new job.")
        path=job/(name+'-'+uuid.uuid4().hex[:6]);path.mkdir()
        entry={'directory':path.name,'started':now(),'status':'running'}
        journal['phases'][name]=entry;dump(state,journal)
        try:
            result=fn(path)
            if result is not None:dump(path/'summary.json',result)
            entry.update(status="complete",finished=now(),files=tree(path))
        except Exception as e:
            entry.update(status="failed",error=type(e).__name__,finished=now())
            raise
        finally:dump(state,journal)
        print('Completed',name)
        return path

    def baseline(path):
        res=subprocess.run([sys.executable,'checks/preflight.py','baseline'],cwd=KIT,check=True,capture_output=True)
        return json.loads(res.stdout)
    stage('baseline',baseline,True)
    refs=locate('provided')
    if cfg['rebuild']:
        archive,media,extra=[locate(k) for k in ['archive','media','earlier']]
        from .pilot_data import historical
        from .pilot_train import train
        from .pilot_validation import sweep
        from .pilot_regression import run as regression
        def original(path):
            if not all((media/k).is_file() for k in {r['file'] for r in read(KIT/'evidence/results.csv')}):raise ValueError("Missing historical recordings")
            subprocess.run([sys.executable,'checks/replay_local.py','--media',str(media),'--out',str(path/'historical')],cwd=KIT,check=True)
        stage('raw014',original)
        stage('inventory',lambda p:historical(KIT/'evidence/prior-videos.csv',archive,media,extra))
        run_dir=stage('fit',lambda p:train(archive,p/'trained.npz',p))
        if digest(run_dir/'trained.npz')!=digest(MODEL):
            raise ValueError("Refit differs from packaged weights. Preserve both. Review software versions before creating a new candidate.")
        stage('validation',lambda p:sweep(p,'val'))
        stage('calibration',lambda p:sweep(p,'calibration'))
        stage('regression',lambda p:regression(media,p/'cases',archive))
    else:
        receipt=verified_evidence(refs)
        def report(p):
            info=json.loads((refs/'training.json').read_text())
            if info['weights_sha256']!=digest(MODEL):raise ValueError("Model differs from training receipt")
            scored=read(refs/'candidate/windows.csv')
            if len(scored)!=69 or any(r['status']!='ok' for r in scored):raise ValueError("Missing regression results")
            return dict(scope='Revalidated packaged evidence. No refitting or raw footage replay.',
                        artifact_count=len(receipt['files']),detector=info['weights_sha256'],
                        windows=len(scored),scores=read(refs/'candidate/scores.csv'))
        stage('prior_development',report)
    def challenge(p):
        result=policy()
        if not result['policy_checks_pass']:raise ValueError("Behavior contract failed")
        return result
    stage('policy',challenge,True)
    def smoke(p):
        from edge.track_clips import run_pilot
        result=run_pilot(APP/'samples/product-test.json',p/'local')
        return dict(seconds=result['duration_s'],observations=len(result['events']),scope="Local smoke only")
    stage('replay',smoke,True)
    journal.update(updated=now(),stage='waiting_for_independent_evidence',
                   release=False,reason='Development recall and evidence requirements unmet. No final media or shadow site mounted.',
                   required={"test_stores":5,"sessions":20,"positive_per_task":200,"negative_per_task":500,
                             "visible_releases_each":100,"shadow_camera_hours":100,"staffed_store_days":10,"soak_hours":72})
    dump(state,journal)
    print('NO-GO. Software checkpoint verified. Independent evaluation withheld.',state)
    return journal

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--resume',action='store_true')
    args=p.parse_args();run(args.config.resolve(),args.resume)
