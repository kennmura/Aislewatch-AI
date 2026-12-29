import subprocess
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from .overlay import report_setting


class Camera(unittest.TestCase):
    def test_profile(self):
        n = ET.fromstring("""<Encoder xmlns='urn:profile'><Resolution><Width>1920</Width>
            <Height>1080</Height></Resolution><RateControl><FrameRateLimit>30</FrameRateLimit>
            </RateControl></Encoder>""")
        self.assertEqual(report_setting(n),"Recorder reports 1920 × 1080, 30 fps limit.")

    def test_unknown(self):
        for width in ("","1e4","-4","20480","???"):
            n = ET.fromstring(f"""<Encoder><Resolution><Width>{width}</Width>
                <Height>1080</Height></Resolution><RateControl><FrameRateLimit>245</FrameRateLimit>
                </RateControl></Encoder>""")
            self.assertEqual(report_setting(n),"Recorder reports resolution unknown, frame rate unknown.")

    def test_visible_crop(self):
        source = Path(__file__).with_name("detail.js").read_text(encoding="utf8")
        test = """
const assert=require('node:assert/strict');
const frame = new Uint8Array(100*80*4);
assert.match(inspectPixels(frame,100,80),/dark/);
assert.match(inspectPixels(frame.fill(255),100,80),/bright/);
assert.match(inspectPixels(frame.fill(125),100,80),/Little edge detail/);
for(let i=0;i<frame.length;i+=24)frame.fill(200,i,i+12);
assert.match(inspectPixels(frame,100,80),/adjacent products/);
assert.throws(()=>inspectPixels(frame,99,80));
"""
        subprocess.run(["node","-"],input=(source+test).encode("utf8"),timeout=10,check=True)


if __name__=="__main__":
    unittest.main()
