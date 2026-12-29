import sys,time,json,psutil
from pathlib import Path
from collections import Counter
from flow28.motion import query,seeds
from flow28.run import decode
from gr28.learn import choice,sha,read,save
from gr28.tracks import sample
from .follow import follow,ARMS

def run(base,prior,output,data):
    start=time.perf_counter()
    if sha(prior/'frozen.json')!='7a3c2ff12a3900e407c07777e7eaced9151057c4a1cf0d95fbfe6007463c23dd':raise ValueError('control')
    old=read(prior/'frozen.json')
    if sha(base/'fit2/model.json')!=old['model'] or sha(prior/'initial.json')!=old['first']:raise ValueError('changed model or seeds')
    init=read(prior/'initial.json')
    models=read(base/'fit2/model.json')
    record=dict(code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},plan=sha(output/'PLAN.md'),
                control=sha(prior/'frozen.json'),model=old['model'],cases={},release=False)
    with (output/'partial.jsonl').open('x') as journal:
        for key,r in old['cases'].items():
            frames=decode(data/(key+'.mp4'),r['digest'])
            auto=seeds(frames[0])
            assists=[query([n/4 for n in box]) for box in init[key]]
            results=follow(frames,auto+assists,sample(120))
            case={'digest':r['digest']}
            for arm,rows in results.items():
                if [e['initial'] for e in rows[:len(auto)]]!=[j['initial'] for j in r['native']['automatic']]:
                    raise ValueError('seeds changed')
                props=[e['track'] for e in rows[:len(auto)] if e['track'] is not None]
                case[arm]=dict(assisted=rows[len(auto):],outcomes=dict(Counter(e['reason'] for e in rows[:len(auto)])),
                               proposals=props,ranking=choice(models,props))
            record['cases'][key]=case
            print(json.dumps({key:case},allow_nan=False),file=journal,flush=True)
            print(key,len(auto),round(time.perf_counter()-start,1),flush=True)
    record.update(seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset)
    save(output/'frozen.json',record)
    print(sha(output/'frozen.json'))
if __name__=='__main__': run(*map(Path,sys.argv[1:]))
