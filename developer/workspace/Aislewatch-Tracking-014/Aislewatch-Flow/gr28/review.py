"""Replay GR1 numerical results without loading any videos or learning weights."""
from pathlib import Path
import json,sys
from .learn import sha,read
from .score import score,require
from .refit import evalset,split
from .combined import join

def verify(base):
    f1,f2,f3=[base/k for k in ('fit1','fit2','fit3')]
    one,two,three=[read(k/'fit.json') for k in (f1,f2,f3)]
    old,aug,union=[read(k/'model.json') for k in (f1,f2,f3)]
    for folder,report in zip((f1,f2,f3),(one,two,three)):
        require(not report['commercial_release'] and report['model']==sha(folder/'model.json'))
        require(all(sha(Path(__file__).with_name(k))==v for k,v in report['code'].items()))
    require(three['prior']==two['model'] and two['parent']==sha(f1/'fit.json'))
    for folder,report in zip((f1,f2),(one,two)):
        require(sha(folder/'fixtures.json')==report['fixtures'])
    require([sha(f3/q) for q in ('simple.json','varied.json')]==three['inputs'])
    common=read(f1/'fixtures.json')+read(f2/'fixtures.json')
    contrast=read(f3/'simple.json')+read(f3/'varied.json')
    val,hard=split(common)[1:]
    require(evalset(old,val)==one['validation'])
    both={**aug,**{'old_'+k:v for k,v in old.items()}}
    require(evalset(both,val)==two['validation'] and evalset(both,hard)==two['shifted'])
    for version,cases,models in [('color',common,aug),('boundaries',contrast,aug),('both',join(common,contrast),aug),('refit',join(common,contrast),union)]:
        _,v,h=split(cases)
        require(three[version]==dict(validation=evalset(models,v),shifted=evalset(models,h)))
    for pred,target,tag in [(base/'frozen.json',base/'score.json','fit1'),(base/'rank2.json',base/'score2.json','fit2')]+[
        (f3/('pred-'+v+'.json'),f3/('score-'+v+'.json'),'fit3' if v=='refit' else 'fit2') for v in ('boundaries','both','refit')]:
        result=score(base,pred,tag)
        require(result==read(target))
        print(pred.name,result['results']['learned']['continuous5'],result['results']['learned']['hits'])
    print('Checked development results, all cases and both readings. No eligibility.')
if __name__=='__main__': verify(Path(sys.argv[1]))
