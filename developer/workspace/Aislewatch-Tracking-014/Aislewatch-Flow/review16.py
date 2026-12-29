"""Local research entry point, never connected to staff queues or live inputs."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import cv2 as cv
from aisle16.engine import replay, Zone
from aisle16.score import frozen
from edge.track_clips import _local

ROOT=Path(__file__).resolve().parent
EVIDENCE=ROOT/'evidence16'

def verify():
    expected=json.loads((EVIDENCE/'freeze.json').read_text())
    actual=frozen()
    if actual['files']!=expected['files']:raise ValueError('Modified code, labels or model. Use a clean build.')
    for name,expected_hash in json.loads((EVIDENCE/'digests.json').read_text()).items():
        p=(EVIDENCE/name).resolve()
        if not p.is_relative_to(EVIDENCE) or hashlib.sha256(p.read_bytes()).hexdigest()!=expected_hash:
            raise ValueError('Mismatched evidence: '+name)
    return actual['environment']==expected['environment']

def checkpoint():
    exact=verify()
    from aisle16.simulation import synthetic
    target=('B','A','basket')
    outputs=[]
    for k in range(8):
        result=synthetic(31,k)
        if bool(result['tracks'])!=(k<4):raise ValueError('Controlled replay changed')
        if result['alerts_enabled'] or result['commercial_release']:raise ValueError('Unsafe configuration')
        outputs.extend(t['placement']['destination'] for t in result['tracks'] if t['placement']['destination'])
    if tuple(outputs)!=target:raise ValueError('Unexpected release result')
    from aisle16.follow import vit
    import numpy as np
    sample=np.random.default_rng(81).integers(0,255,(192,192,3),dtype=np.uint8)
    tracker=vit(sample,(65,65,48,48))
    tracker.update(sample)
    print('Local tracking smoke passed. Eight generated sequences, including both shelf routes and a basket.')
    if not exact:print('Runtime differs from the tested computer. Recheck performance locally.')
    print('NO-GO. Research replay only. Human review required. No staff alerts.')
    return 0

def run(p,config,output):
    verify()
    name=_local(p)
    cfg=json.loads(_local(config).read_text(encoding='utf-8-sig'))
    if not isinstance(cfg,dict) or set(cfg)-{'zones','start','end','seed','rim','rate','overhead','neural'}:raise ValueError('Unknown configuration fields')
    zones=[Zone(**v) for v in cfg.pop('zones')]
    for field in ['neural','overhead']:
        if field in cfg and type(cfg[field])!=bool:raise ValueError(field+' must be Boolean')
    for field in ['start','end','rate']:
        if field in cfg and not math.isfinite(cfg[field]):raise ValueError('Invalid number')
    seed=cfg.get('seed')
    if seed is not None:
        if set(seed)-{'source','seconds','box'} or not math.isfinite(seed['seconds']) or seed['seconds']<0:
            raise ValueError('Invalid assisted starting observation')
        Zone('seed','shelf',seed['box'])
        if seed.get('source') and not any(z.id==seed['source'] and z.kind=='shelf' for z in zones):raise ValueError('Unknown starting shelf')
        cfg.setdefault('start',seed['seconds'])
        cfg.setdefault('rate',30)
    target=_local(output)
    if target.exists() or target.suffix.lower()!='.json':raise ValueError('Use a fresh .json output')
    result=replay(name,zones,**cfg)
    if seed is not None and cfg.get('rim') is None:
        from release16 import audit
        result['fixed_zone_check']=audit(name,result['tracks'],zones,rate=cfg['rate'])
    result['zones']=[vars(z) for z in zones]
    result['notice']='Unverified local proposals. Missing observations and hidden releases are unresolved.'
    with target.open('x',encoding='utf-8') as out:json.dump(result,out,allow_nan=False)
    print(result['mode'],len(result['tracks']),'candidate tracks. Review the boxes on the original recording.')
    print('NO-GO. Staff alerts remain disabled.')

if __name__=='__main__':
    cv.setNumThreads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('paths',nargs='*',metavar='FILE')
    args=parser.parse_args()
    if args.check and not args.paths:checkpoint()
    elif len(args.paths)==3 and not args.check:run(*args.paths)
    else:parser.error('Use --check or VIDEO CONFIG.json NEW_OUTPUT.json')
