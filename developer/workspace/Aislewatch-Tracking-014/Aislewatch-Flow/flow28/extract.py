from gr28.learn import read,save
from pathlib import Path
import sys

def first(folder):
    readings=[read(folder/('label28'+v)/'labels.json') for v in ('a','b')]
    out={k:[row[k]['boxes'][0] for row in readings] for k in readings[0]}
    if len(out)!=11 or not all(box and len(box)==4 for pair in out.values() for box in pair): raise ValueError('first-only assistance unavailable')
    save(folder/'flow28/initial.json',out)
if __name__=='__main__': first(Path(sys.argv[1]))
