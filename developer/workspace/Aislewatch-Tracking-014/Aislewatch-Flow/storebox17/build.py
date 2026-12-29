"""Create an isolated StoreBox development tree, never mutate 0.15/0.16."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import sys

ROOT=Path(__file__).resolve().parent.parent
def replace(s,before,after):
    if s.count(before)!=1:raise ValueError('Baseline changed. Review patch: '+before[:48])
    return s.replace(before,after)
def overlay(key,src):
    if key=='edge/app.py':
        src=replace(src,'    storage = Storage(home or os.environ.get("AISLEWATCH_HOME") or Path.home()/".aislewatch")','    from storebox17 import private_home\n    storage = Storage(private_home.directory(home))')
        src=replace(src,'        with storage.exclusive():','        with storage.exclusive():\n            private_home.initialize(storage.home)')
        before='    @api.post("/api/cameras")'
        src=replace(src,before,'    from storebox17.routes import mount\n    mount(api,owner,storage,workers,require_capacity,entitlement,public_camera)\n\n'+before)
        src=replace(src,'        check_uri(data.url)\n        return add_camera(data, user)','        raise HTTPException(409,"Test the input and save it paused in Camera setup.")')
        src=replace(src,'        return FileResponse(ROOT / "samples" / "shelf-test.mp4", media_type="video/mp4")','        raise HTTPException(404,"No demonstration media installed.")')
    elif key=='edge/phone.py':
        src=replace(src,'self.enabled = os.environ.get("AISLEWATCH_PHONE_ENABLED") == "1"','self.enabled = False  # No delivery in this development preview.')
    elif key=='web/alerts.js':
        src=replace(src,"const supported=()=>typeof Notification!=='undefined'&&window.isSecureContext;","const supported=()=>false;")
        src=replace(src,'export function announce(item){','export function announce(item){\n  if(item.live)return;')
    elif key=='web/inbox.js':
        src=replace(src,'Use a local RTSP stream, or try the included shelf-test.mp4 through Import video.','Test a camera or recorder on the store network, or import an approved local video.')
    elif key=='edge/workers.py':
        src=replace(src,"UPDATE cameras SET status='connecting',updated_at=? WHERE live=1 AND enabled=1","UPDATE cameras SET status='paused',enabled=0,updated_at=? WHERE live=1 AND enabled=1")
        src=replace(src,'    def startup(self):','    def startup(self):\n        from storebox17.media import recover\n        recover(self.store)')
        start=src.index('                def complete(new):')
        end=src.index('                return complete',start)
        src=src[:start]+"""                def complete(new):
                    from storebox17.media import extend
                    if not extend(self.store,self.lock,eid,new):
                        log.warning("Extended clip unavailable. Check playback and media storage.")
"""+src[end:]
    elif key=='edge/vision.py':
        src=replace(src,'    if live:\n        try:\n            url = urlsplit(source)',
            "    if live and source.startswith('usb:'):\n        from storebox17.adapter import usb_input\n        cmd += usb_input(source)\n    elif live:\n        try:\n            url = urlsplit(source)")
        src=replace(src,'stdin=sp.PIPE if live else sp.DEVNULL',"stdin=sp.PIPE if live and not source.startswith('usb:') else sp.DEVNULL")
        src=replace(src,'        if live:\n            manifest =',"        if live and not source.startswith('usb:'):\n            manifest =")
    elif key=='web/cameras.js':
        src=replace(src,' To test, select samples/shelf-test.mp4.','')
        src="import {setupCamera} from './wizard.js';\n"+src
        src=replace(src,"    const label=cam.demo?'Sample':cam.live?'RTSP':'Recording';","    const label=cam.demo?'Sample':cam.live?'Camera':'Recording';")
        src=replace(src,"  if(['upload','add'].includes(key))return cameraForm(key,null,refresh,go);",
            "  if(key==='add')return setupCamera(refresh,go);\n  if(key==='upload')return cameraForm(key,null,refresh,go);")
    elif key=='web/main.css':
        src+='\n'+(ROOT/'storebox17/wizard.css').read_text(encoding='utf8')
        src+='\n#sourceFields{display:grid;gap:.9rem}#sourceFields [hidden],#trial[hidden]{display:none!important}#trial{width:100%;aspect-ratio:16/9;object-fit:contain;background:#182622;border-radius:9px}#setupCamera #result{flex:1;line-height:1.45}#setupCamera .fine{line-height:1.45}#setupCamera select{min-width:0;width:100%}#setupCamera .pair{align-items:end}#setupCamera .tick{align-items:center}#setupCamera button:disabled{opacity:.55;cursor:not-allowed}@media(max-width:470px){#setupCamera .pair{flex-direction:column;align-items:stretch}}\n'
    elif key=='web/main.js':
        src=replace(src,"${action('notices','bell','','','Notifications')}","<small>Development · Local review only</small>")
        src=''.join(v for v in src.splitlines(keepends=True) if 'name="demo"' not in v)
    elif key=='install.py':
        src=replace(src,'((3,11),(3,12))','((3,11),(3,12),(3,13))')
        src=src.replace('3.12 or 3.11','3.11 to 3.13')
        src=replace(src,'        extra=[] if shutil.which("ffmpeg") else ["imageio-ffmpeg>=0.6,<1"]',
          '''        extra=[] if shutil.which("ffmpeg") else ["imageio-ffmpeg>=0.6,<1"]
        wheels=os.environ.get("AISLEWATCH_WHEELHOUSE")
        if wheels:extra += ["--no-index","--find-links",str(Path(wheels).resolve(strict=True))]''')
    elif key=='run.py':
        src=src[:src.index('def check():')]+'''def check():
    from storebox17.doctor import self_check
    import json
    report=self_check()
    print(json.dumps(report,indent=2))
    if not report['ok']:
        raise RuntimeError("StoreBox failed the local video check. See STOREBOX.md.")
    if not (ROOT/'web/index.html').is_file():
        raise RuntimeError("Incomplete installation.")
    print("StoreBox engineering preview. NO-GO for sale. Local input check only.")

'''+src[src.index('def main():'):]
        src=''.join(v for v in src.splitlines(keepends=True) if 'add_argument("--phone"' not in v)
        src=src[:src.index('    if opt.phone:')]+'    from edge.app import app\n'+src[src.index('    for k in ("AISLEWATCH_PUSHOVER_USER"'):]
        src=src.replace('See README.md','See STOREBOX.md').replace('private AISLEWATCH_HOME','private AISLEWATCH_PREVIEW_HOME')
    return src
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(dst):
    from tools.store_bundle import STORE_FILES
    dst=Path(dst).absolute()
    if dst.exists() or dst.resolve().is_relative_to(ROOT):raise ValueError('Choose a new directory outside the frozen app')
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        out=Path(tmp)/'Aislewatch'
        # No samples, no developer records, no data directories and no seller services.
        sources={n:n for n in STORE_FILES if not n.startswith('samples/') and n not in ['README.md','Start-With-Phone.cmd','Review-Products.html','Track-Products.cmd']}
        sources['Start-Aislewatch.cmd']='storebox17/Preview.cmd'
        for name in ['__init__.py','adapter.py','onvif.py','routes.py','doctor.py','media.py','private_home.py']:
            sources['storebox17/'+name]='storebox17/'+name
        sources.update({'STOREBOX.md':'storebox17/STOREBOX.md','web/wizard.js':'storebox17/wizard.js',
                        'verify_install.py':'storebox17/verify_install.py'})
        for name,source in sources.items():
            old=ROOT/source
            if not old.is_file() or old.resolve()!=old:raise ValueError('Missing or linked '+source)
            p=out/name
            p.parent.mkdir(parents=True,exist_ok=True)
            if name in ('edge/app.py','edge/vision.py','edge/workers.py','edge/phone.py','web/alerts.js','web/inbox.js','web/cameras.js','web/main.css','web/main.js','install.py','run.py'):
                t=overlay(name,old.read_text(encoding='utf8'))
                if name.endswith('.py'):compile(t,name,'exec')
                p.write_text(t,encoding='utf8',newline='\n')
            else:shutil.copyfile(old,p)
        hashes={key:sha(out/key) for key in sorted(sources)}
        manifest=out/'MANIFEST.json'
        manifest.write_text(json.dumps(dict(version='0.17-development',release=False,files=hashes),indent=2),encoding='utf8')
        print('NO-GO development manifest SHA256',sha(manifest))
        out.rename(dst)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory',type=Path)
    build(parser.parse_args().new_directory)
