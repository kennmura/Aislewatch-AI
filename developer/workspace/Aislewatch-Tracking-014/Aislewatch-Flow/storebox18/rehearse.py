"""Window and synthetic RTSP integration test, no physical or store access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,os
from storebox17.build import build,replace
from .overlay import modify

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory() as tmp:
        tree = Path(tmp)/"fixture"
        build(tree)
        modify(tree)
        js = (ROOT/"storebox17/dashboard.cjs").read_text(encoding="utf8")
        js = replace(js,"    await inp('channel').fill('3');\n    await inp('host')",
        """    assert.match(await inp('qualityAdvice').textContent(),/Substream/);
    await inp('stream').selectOption('main');
    assert.match(await inp('qualityAdvice').textContent(),/Main stream/);
    await inp('stream').selectOption('sub');
    await inp('channel').fill('3');
    await inp('host')""")
        js = replace(js,"    assert(await inp('zoneBox').isVisible());",
        """    assert(await inp('zoneBox').isVisible());
    await inp('detailPanel').waitFor({state:'visible'});
    assert.match(await inp('detailNote').textContent(),/Selected preview area/);
    assert(await inp('shelfDetail').evaluate(e=>e.width>350&&e.height>75));
    assert(await save.isDisabled());""")
        js = replace(js,"    assert.equal(await inp('profile').inputValue(),'p2');",
        """    assert.equal(await inp('profile').inputValue(),'p2');
    assert.match(await inp('qualityAdvice').textContent(),/640 × 360, 8 fps limit/);
    await inp('profile').selectOption('p1');
    assert.match(await inp('qualityAdvice').textContent(),/1920 × 1080, 30 fps limit/);
    assert(await save.isDisabled());
    assert(await inp('detailPanel').isHidden());
    await inp('host').fill('192.168.12.22');
    assert.doesNotMatch(await inp('qualityAdvice').textContent(),/1920/);""")
        (Path(tmp)/"dashboard.cjs").write_text(js,encoding="utf8")
        runner = (ROOT/"storebox17/dashboard_test.py").read_text(encoding="utf8")
        runner = replace(runner,"BASE=Path(__file__).resolve().parents[1]","BASE=Path("+repr(str(ROOT))+")")
        runner = replace(runner,"[dict(token='p2',label='Synthetic substream')]",
            """[dict(token='p2',label='Substream',encoder='Recorder reports 640 × 360, 8 fps limit.'),
                dict(token='p1',label='Main',encoder='Recorder reports 1920 × 1080, 30 fps limit.')]""")
        script = Path(tmp)/"fixture.py"
        script.write_text(runner,encoding="utf8")
        env = {k:v for k,v in os.environ.items() if not k.startswith("AISLEWATCH_")}
        env["PYTHONPATH"]=os.pathsep.join([str(tree),str(ROOT/"storebox17"),env.get("PYTHONPATH","")])
        env["PYTHONNOUSERSITE"]="1"
        env["PYTHONDONTWRITEBYTECODE"]="1"
        subprocess.run([sys.executable,"-B",str(script)],cwd=tree,env=env,check=True,timeout=130)
        print("Shelf area, profile guidance and invalidation passed. NO-GO. No persistent copy.")


if __name__=="__main__":
    main()
