"""Changes for a temporary test tree only. Never change the original preview."""
from pathlib import Path
from storebox17.build import replace,sha

HERE = Path(__file__).resolve().parent
ORIGINAL = "badb43e38ef457f01c78181f603c4a0791339e73f030e8f78b4ffec605eab77d"


def report_setting(node):
    """Reported encoder metadata only. Missing values stay unknown."""
    def integer(text,maximum):
        if isinstance(text,str) and 1<=len(text)<=5 and text.isascii() and text.isdecimal():
            value = int(text)
            if 0<value<=maximum:
                return value
        return None
    w = integer(node.findtext('./{*}Resolution/{*}Width',''),16384)
    h = integer(node.findtext('./{*}Resolution/{*}Height',''),16384)
    rate = integer(node.findtext('./{*}RateControl/{*}FrameRateLimit',''),240)
    size = f'{w} × {h}' if w and h else "resolution unknown"
    timing = f'{rate} fps limit' if rate else "frame rate unknown"
    return f"Recorder reports {size}, {timing}."


def modify(root):
    from inspect import getsource
    from storebox17.verify_install import verify
    verify(root,ORIGINAL)
    js = root/"web/wizard.js"
    s = js.read_text(encoding="utf8")
    s = replace(s,'    <section class="connection-check">',
                '''    <section class="connection-check">
    <span class="fine" id="qualityAdvice" aria-live="polite"></span>''')
    s = replace(s,'    <span role="status"', '''    <div id="detailPanel" hidden>
      <canvas id="shelfDetail" aria-label="Selected shelf preview"></canvas>
      <span class="fine" id="detailNote"></span>
    </div>
    <span role="status"''')
    s = replace(s,'  function setArea(box){','  const detail=detailPanel(field,preview);\n  function setArea(box){\n    detail(box);')
    s = replace(s,'    const kind=field(\'kind\').value;', "    profileHelp(field);\n    const kind=field('kind').value;")
    s = replace(s,'field(\'profile\').replaceChildren(...got.profiles.map(p=>new Option(p.label,p.token)));',
                """field('profile').replaceChildren(...got.profiles.map(p=>{
          const o=new Option(p.label,p.token);
          o.dataset.encoder=p.encoder||'Encoder details unavailable.';
          return o;
        }));
        profileHelp(field);""")
    js.write_text(s+'\n'+(HERE/"detail.js").read_text(encoding="utf8"),encoding="utf8")
    css=root/"web/main.css"
    with css.open("a",encoding="utf8") as f:
        f.write("""
#qualityAdvice,#detailNote{display:block;line-height:1.45}
#detailPanel{display:grid;gap:.55rem;min-width:0;padding:.65rem;background:#eff5f1;border-radius:.65rem}
#detailPanel[hidden]{display:none}
#shelfDetail{display:block;width:100%;max-height:7.5rem;object-fit:contain;background:#1b2923;border-radius:.32rem}
#setupCamera .connection-check{min-width:0}
""")
    py = root/"storebox17/onvif.py"
    s = replace(py.read_text(encoding="utf8"),"choices.append({'token':token,'label':label})",
         "choices.append({'token':token,'label':label,'encoder':report_setting(info)})")
    s += "\n"+getsource(report_setting)
    compile(s,"onvif.py","exec")
    py.write_text(s,encoding="utf8")
    # Keep the original manifest unchanged. This deliberately modified copy
    # cannot pass installation checks and only lives in the test directory.
