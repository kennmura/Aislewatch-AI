"""Isolated wizard source. No network, settings, camera or job capabilities."""
from pathlib import Path
import os,subprocess,json,sys
from storebox17.build import replace
from .sample import original,sample
from .source import group
from .route import request

HERE=Path(__file__).resolve().parent


def wizard(changed):
    text=(HERE.parent/"storebox17/wizard.js").read_text(encoding="utf8")
    text=replace(text,"import {dialog,footer,request,modal,submit,toast} from './core.js';","")
    text=replace(text,"export function setupCamera","function setupCamera")
    if not changed:
        return text
    text=replace(text,'<section class="connection-check">',
        '<section class="connection-check"><p class="fine" id="profileAdvice" role="status" aria-live="polite" hidden></p>')
    text=replace(text,"    const kind=field('kind').value;",
        "    profileHelp(field);\n    const kind=field('kind').value;")
    text=replace(text,"    if(pending)return;",
        """    if(pending)return;
    if(profiles){
      field('profile').replaceChildren();
      profileHelp(field);
    }""")
    text=replace(text,"field('profile').replaceChildren(...got.profiles.map(p=>new Option(p.label,p.token)));",
                 "presentProfiles(field,got.profiles);")
    text=replace(text,"""        ticket=got.ticket;
        preview.src='data:image/jpeg;base64,'+got.preview;""",
        """        const again=()=>Error('Unable to display the preview. Test this input again.');
        if(typeof got.ticket!=='string'||!got.ticket.trim()||
            typeof got.preview!=='string'||!got.preview.length)throw again();
        preview.src='data:image/jpeg;base64,'+got.preview;
        try{await preview.decode();}catch{throw again();}
        if(revision!==r||!form.isConnected||!modal.open)return;
        if(!preview.complete||!preview.naturalWidth||!preview.naturalHeight)throw again();
        ticket=got.ticket;""")
    text=replace(text,"    clear();fields.querySelectorAll('input')",
        "    field('profile').replaceChildren();profileHelp(field);clear();fields.querySelectorAll('input')")
    return text+"\n"+(HERE/"advice.js").read_text(encoding="utf8")


def run():
    if sys.argv[1:]:
        raise ValueError("No inputs accepted")
    root=sample()
    base=original(root)
    code,response,stage=request("available")
    if code!=200 or response!={"profiles":group(root,base)}:
        raise ValueError("Unexpected generated profile response")
    after=response["profiles"]
    env={k:v for k,v in os.environ.items() if k.upper() in (
        "SYSTEMROOT","SYSTEMDRIVE","PATH","TEMP","TMP","NODE_PATH","TEST_CHROMIUM","USERPROFILE","APPDATA",
        "LOCALAPPDATA","WINDIR","COMSPEC","PATHEXT","PROGRAMFILES")}
    for key,rows in (("original",base),("changed",after)):
        data=json.dumps(dict(key=key,rows=rows,code=wizard(key=="changed")))
        if "private-source" in data:
            raise ValueError("Source disclosed")
        subprocess.run(["node",str(HERE/"browser.cjs")],input=data,text=True,encoding="utf8",
                       check=True,timeout=60,env=env)


if __name__=="__main__":
    run()
