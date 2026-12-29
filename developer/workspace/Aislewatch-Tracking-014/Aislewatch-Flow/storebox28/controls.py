from pathlib import Path
import sys,subprocess,tempfile,psutil,time
from gr28.learn import read,save,sha
from .replay import CODECS,make,frames,ZONE,require
from .repeat import inspect

def study(folder):
    start=time.perf_counter()
    previous=read(folder/'evidence.json')
    controls=[]
    for row in previous['cases']:
        with tempfile.TemporaryDirectory() as tmp:
            key=row['codec']; path=make(Path(tmp),row['scene'],key)
            require(sha(path)==row['sha256'])
            result=inspect(frames(path),ZONE,20,4)
            controls.append(dict(name=row['scene'],codec=key,check=result))
            print(row['scene'],key,result['state'],result['repeated'],flush=True)
            if row['scene']!='moving':continue
            for name,size in [('exact',20),('shifted',27)]:
                # Re-encode a finite periodic source with new monotone timestamps.
                dest=Path(tmp)/('repeat'+name+path.suffix)
                subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-protocol_whitelist','file','-i',str(path),
                    '-vf',f'trim=end_frame={size},loop=loop=-1:size={size}:start=0,setpts=N/(20*TB)',
                    '-frames:v','80','-an',*CODECS[key],'-threads','1',str(dest)],check=True,timeout=30)
                report=inspect(frames(dest),ZONE,20,4)
                controls.append(dict(name=name,codec=key,check=report))
                print(name,key,report['state'],report['repeated'],flush=True)
    save(folder/'repeats.json',dict(cases=controls,seconds=time.perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset,
        hashes={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},release=False))
if __name__=='__main__':study(Path(sys.argv[1]))
