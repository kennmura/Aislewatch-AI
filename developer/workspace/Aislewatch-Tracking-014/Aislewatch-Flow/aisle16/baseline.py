"""Run the unmodified 0.15 detector over each continuous new recording."""
from pathlib import Path
from edge.pilot import analyze
import sys,cv2,json,hashlib
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).parent/'evaluation'
def inputs(media,name):
    p=media/(name+'.mp4')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=json.loads((ROOT/(name+'.mp4.json')).read_text())['sha256']:raise ValueError('Wrong source media')
    return p,json.loads((ROOT/(name+'-zones.json')).read_text())
def baseline(media,out):
    out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    def run(name):
        p,zones=inputs(media,name)
        hw=920/680*9/16
        def convert(b):
            l,t,r,d=b
            # Quantize shared edges once, so rounding cannot create a 1px overlap.
            x=round(((1-hw)/2+hw*l)*640)
            y=round(t*360)
            return [x/640,y/360,(round(((1-hw)/2+hw*r)*640)-x)/640,(round(d*360)-y)/360]
        shelves={z['id']:convert(z['box']) for z in zones}
        data=analyze(p,shelves,start_s=.5,end_s=130 if name=="merl1" else 125)
        (out/(name+'.json')).write_text(json.dumps(data))
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,['merl1','merl10']))
if __name__=='__main__':baseline(Path(sys.argv[1]),Path(sys.argv[2]))
