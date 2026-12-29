"""Audit numeric metadata completeness, no video ingestion or label exports."""
from collections import Counter
from pathlib import Path
import json
def counts():
    p=Path(__file__).resolve().parents[5]/'release/runs/units32/metadata.json'
    m=json.loads(p.read_text(encoding='utf8'))
    if len(m['sources'])!=3 or len(set(x['source'] for x in m['sources']))!=3:raise ValueError('inventory')
    counts=Counter()
    for source,n in zip(m['sources'],[21,17,21],strict=True):
        rows=source['segments']
        if len(rows)!=n:raise ValueError('coverage')
        end=0
        for j,(index,a,b,group) in enumerate(rows):
            if index!=j or a!=end or b<=a or group not in (0,1):raise ValueError('sequence')
            end=b
            counts['segments']+=1
            counts['group_references']+=group
            counts['three_second']+=int(b-a==30)
        counts['streams']+=1
    return dict(counts)
if __name__=='__main__':print(counts())
