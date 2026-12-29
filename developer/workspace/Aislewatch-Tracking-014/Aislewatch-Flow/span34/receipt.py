"""Verify complete saved scores, lifetimes and window differences without media."""
from . import audit as A
from gr28.learn import infer

need=A.need


def validate(obj):
    A.verify(obj)
    model=A.S.model()
    ceilings=A.R.forest(model)
    total=0
    compared=0
    summary={}
    for clip in obj['clips'].values():
        for arm,events in clip['details'].items():
            for k,entry in events.items():
                original=clip['replay'][arm]['paths'][k]
                union=set()
                tallies=[]
                for i,t in entry['tracks'].items():
                    h=t['hits']
                    need(h and h==sorted(set(h)) and t['first']<=min(h)<=max(h)<=t['last'])
                    need(0<=t['exact']<=len(h)<=t['inside']==t['marked_only']['points'])
                    need(t['before']>=0 and t['after']>=0)
                    union.update(h)
                    tallies.append(len(h))
                    for a in ('full','marked_only'):
                        v=t[a]
                        total+=1
                        need(1<=v['points']<=v['span'])
                        if v['points']<6:
                            need(v['stage']=='short' and 'score' not in v)
                        elif v['extent']<12:
                            need(v['stage']=='low_extent' and 'score' not in v)
                        else:
                            f=v['features']
                            need(set(f)==set(model['names']))
                            need(f['extent']==v['extent'] and f['span']==f['fill']==1.0)
                            need(f['coverage']==v['points']/v['span'])
                            vector={'features':[f[name] for name in model['names']]}
                            observed=A.R.explain(model,ceilings,vector)
                            need(observed['score']==infer(model,vector))
                            need(all(v[field]==value for field,value in observed.items()))
                            need(v['stage']==('approved' if v['score']>=.5 else 'below'))
                            compared+=1
                need(max(tallies,default=0)==original['best'])
                need(len(union)==original['covered'] and union.isdisjoint(original['misses']))
                need(len(union)+len(original['misses'])==original['n'])
                if entry['matched'] is not None:
                    selected=entry['tracks'][entry['matched']]
                    summary[arm+'_'+k]=[selected[name]['stage'] for name in ('full','marked_only')]
    return dict(sha256=A.sha(A.OUT),vectors_examined=total,model_scores_replayed=compared,
                selected_full_then_marked=summary,verification_code=A.sha(__file__))


if __name__=='__main__':
    path=A.D/'receipt.json'
    data=validate(A.read(A.OUT))
    if A.sys.argv[1:]==['--record']:
        A.save(path,data)
    elif A.sys.argv[1:]==['--verify']:
        need(A.read(path)==data)
    else:
        raise SystemExit(2)
    print('checked',data['vectors_examined'],'summaries and',data['model_scores_replayed'],'scores')
