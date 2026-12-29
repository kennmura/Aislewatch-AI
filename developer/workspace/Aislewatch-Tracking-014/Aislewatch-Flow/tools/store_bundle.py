"""Build an allowlisted store package, excluding seller services and local state."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import os
import tempfile
ROOT=Path(__file__).resolve().parents[1]
STORE_FILES=[
    'edge/pilot.py','edge/pilot_replay.py','edge/pilot_state.py','edge/pilot_features.py','edge/pilot15.npz',
    'edge/pilot_equipment.py','docs/PILOT-WORKER.md','docs/PILOT-INSTALL.md',
    'README.md','NOTICE.md','docs/RetailAction/Notice.txt','docs/RetailAction/LICENSE','Start-Aislewatch.cmd','Start-With-Phone.cmd','start.sh','install.py','run.py','requirements.txt','Setup-Vision.cmd','Setup-Review.cmd','setup-vision.sh','edge/handling.json','edge/interaction-ml.json','edge/lab-policy.json',
    *['edge/'+s+'.py' for s in ('__init__','alerts','phone','viewer','app','db','codec','entitlements','reset_password','vision','vision_benchmark','vision_pose','workers','flow','journey','markers','setup_models','behavior','sequence','continuity','shelf_ml','interaction_ml','placement')],
    *['web/'+s for s in ('Inter_400Regular.ttf','Inter_700Bold.ttf','OFL.txt','LUCIDE-LICENSE.txt','index.html','mark.svg','main.css','main.js','alerts.js','viewer.html','viewer.css','viewer.js','manage.js','inbox.js','icons.js','cameras.js','core.js','journey.js')],
    'edge/lab_ensemble.py','edge/lab-ensemble.json','edge/follow_mark.py','edge/reacquire.py','edge/shelf_evidence.py','edge/shelf-evidence.json','edge/item_tracks.py', 'edge/item_fusion.py', 'edge/track_desktop.py', 'edge/track_clips.py',
    'edge/temporal.py','edge/temporal-model.json', 'docs/PRODUCTS.md','Track-Products.cmd','Review-Products.html',
    'samples/product-test.mp4','samples/product-test.json',
    'samples/shelf-test.mp4',
    'samples/shelf-test.jpg',
    *['docs/'+s+'.md' for s in ('CAMERA','SECURITY','PHONE','VIEWER','EDGE','ML','DATASET','JOURNEY','MARKERS','MODELS','EVIDENCE','FIRST-PILOT','REAL-TESTS','ACCURACY','VALIDATION')],
]

def build():
    target=ROOT/'distribution'
    target.mkdir(exist_ok=True)
    if target.is_symlink():
        raise RuntimeError('Choose a clean project directory')
    with tempfile.TemporaryDirectory(dir=target) as folder:
        tmp=Path(folder)/'Aislewatch-Store.zip'
        with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=8) as z:
            for name in sorted(STORE_FILES):
                path=ROOT/name
                if path.resolve()!=path or not path.is_file():
                    raise RuntimeError('Missing or linked path '+name)
                z.write(path,'Aislewatch-Store/'+name)
        with ZipFile(tmp) as z:
            if z.testzip() or len(z.namelist())!=len(set(STORE_FILES)):
                raise RuntimeError('Verification failed')
        print(hashlib.sha256(tmp.read_bytes()).hexdigest(),tmp.name)
        os.replace(tmp,target/tmp.name)

if __name__=='__main__':
    build()
