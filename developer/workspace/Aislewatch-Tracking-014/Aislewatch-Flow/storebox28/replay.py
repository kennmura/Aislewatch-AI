"""Local encoded fixture check only. No external source, no network protocol."""
import sys,subprocess,tempfile,time,psutil
from pathlib import Path
import cv2 as cv
from storebox23.timing import pictures
from gr28.learn import save,sha
from .area import assess,require
MODES=['moving','held_with_overlay','static','other_lane','tail','distractor']
CODECS={'lossless':['-c:v','libx264','-preset','ultrafast','-crf','0'],
        'h264':['-c:v','libx264','-preset','veryfast','-crf','26'],'jpeg':['-c:v','mjpeg','-q:v','5']}
ZONE={'shelf':(.2,.2,.8,.8)}

def make(folder,kind,key):
    clip=folder/('scene.avi' if key=='jpeg' else 'scene.mp4')
    src='testsrc2=size=480x320:rate=20:duration=4'
    still='color=gray:size=480x320:rate=20:duration=4'
    filt={'moving':src,'static':still,'held_with_overlay':src+',drawbox=x=0:y=40:w=480:h=280:color=gray:t=fill',
          'other_lane':src+',drawbox=x=0:y=0:w=414:h=320:color=gray:t=fill',
          'tail':src+',trim=end_frame=40,tpad=stop=40:stop_mode=clone',
          'distractor':still+'[base];testsrc2=size=86x72:rate=20:duration=4[sign];[base][sign]overlay=x=140:y=100'}[kind]
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-protocol_whitelist','file','-filter_threads','1','-f','lavfi','-i',filt,'-an',
                    *CODECS[key],'-threads','1',str(clip)],timeout=30,check=True)
    return clip

def frames(clip):
    v=cv.VideoCapture(str(clip),cv.CAP_FFMPEG)
    try:
        while True:
            ok,frame=v.read()
            if not ok: break
            yield v.get(cv.CAP_PROP_POS_MSEC)/1000,frame
    finally: v.release()

def run(folder):
    cv.setNumThreads(1)
    start=time.perf_counter()
    cases=[]
    for kind in MODES:
        for key in CODECS:
            with tempfile.TemporaryDirectory() as tmp:
                file=make(Path(tmp),kind,key)
                full=pictures(im for t,im in frames(file))
                report=assess(frames(file),ZONE,20,4)
                require(full['decoded']==report['decoded']==80)
                print(kind,key,full['state'],report['counts'],report['unobserved'],flush=True)
                cases.append(dict(scene=kind,codec=key,sha256=sha(file),prior=full,advisory=report))
    save(folder/'evidence.json',dict(cases=cases,release=False,elapsed=time.perf_counter()-start,
        peak_bytes=psutil.Process().memory_info().peak_wset,code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))
if __name__=='__main__': run(Path(sys.argv[1]))
