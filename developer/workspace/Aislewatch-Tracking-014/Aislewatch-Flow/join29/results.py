"""Score the frozen picks after training. New engineering labels never affect training."""
import sys
from gr28.learn import read,save,sha
from gr28.score import require
from path29.measure import readings,measure
from .prepare import BASE,P,ROOT

def compare():
    require(sha(BASE/'predictions.json')==read(BASE/'study.json')['predictions'])
    items=read(BASE/'predictions.json')
    prior=read(P/'score.json')
    require(set(items)==set(prior['results']))
    for f,h in prior['labels'].items():require(sha(ROOT/f)==h)
    summary={'gr1':{},'g1':{}}
    details={}
    for key,item in items.items():
        s=summary['g1' if key=='g1' else 'gr1']
        wh=read(P/'records'/(key+'.json'))['size']
        a,b=[readings(ROOT,key,k) for k in 'ab']
        options=[measure(t,a,b,wh) for t in item['observations']]
        ctrl=prior['results'][key]['arms']['combined']['C']
        result=details[key]={'control':ctrl}
        for mode in ['motion','joined']:
            i=item[mode]
            result[mode]=options[i] if i is not None else measure(None,a,b,wh)
            members=[m for j,m in enumerate(options) if mode=='joined' or len(item['observations'][j]['ids'])==1]
            result[mode]=dict(result[mode],available=len(members),ceiling=int(any(t['full'] for t in members)),
                oracle=max([0]+[t['hits'] for t in members]),gained=int(not ctrl['full'] and result[mode]['full']),
                lost=int(ctrl['full'] and not result[mode]['full']))
        for k,row in result.items():
            tally=s.setdefault(k,{})
            for col,x in row.items():
                if col!='at':tally[col]=tally.get(col,0)+x
    return dict(scores=summary,details=details,study=sha(BASE/'study.json'),prior=sha(P/'score.json'),commercial_release=False)

if __name__=='__main__':
    res=compare()
    if sys.argv[1:]==['--verify']:require(res==read(BASE/'score.json'))
    else:save(BASE/'score.json',res)
    print(res['scores'])
