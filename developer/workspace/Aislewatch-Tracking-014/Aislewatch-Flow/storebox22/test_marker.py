from pathlib import Path
import json
from unittest import TestCase
from . import marker as m


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def verify():
    first=m.HERE/"pred"
    second=m.HERE/"pred2"
    if (read(first/"freeze.json")["code"]!=m.digest(m.HERE/"marker_before.py")
            or read(second/"freeze.json")!=m.stamp()):
        raise ValueError("Reader drift")
    first_files=read(first/"index.json")["files"]
    files=read(second/"index.json")["files"]
    expected={codec+"_"+tag for codec in m.CODECS for tag in m.CASES}
    if set(files)!=expected or len(first_files)!=20:
        raise ValueError("Unexpected controls")
    for codec in m.CODECS:
        for tag in m.CASES:
            key=codec+"_"+tag
            file=second/(key+".json")
            d=read(file)
            if m.digest(file)!=files[key] or len(d["visible"])!=m.N:
                raise ValueError("Recording mismatch")
            if key in first_files:
                old=first/(key+".json")
                if m.digest(old)!=first_files[key] or d!=read(old):
                    raise ValueError("Existing observation changed")
            expect={"same":[(11,"same")],"different":[(11,"different")],"basket":[(11,"basket")],
                    "held":[(11,"basket")],"two":[(11,"different")],
                    "two_smooth":[(11,"different"),(32,"different")]}
            actual=sorted((v["unit"],v["transition"]) for v in d["candidates"])
            if actual!=expect.get(tag,[]):
                raise ValueError("Unexpected pair")
            if (d["placement"] is not None or d["release"] is not False or d["staff"] is not None or
                    any(p["physical_release"] is not None or p["staff"] is not None or
                        p["prior_observation"]>p["latest_observation"] for p in d["candidates"])):
                raise ValueError("Unverified physical outcome")
    return len(files)


class MarkerContinuity(TestCase):
    def path(self,change=None):
        q=m.Pairing(m.ZONES)
        for n,x in enumerate([.2]*4+[.36,.43,.45,.49,.53,.59,.65]+[.8]*5):
            points=[(4,x,.2)]
            tick=n
            if change=="timing" and n>=8:
                tick+=1
            if change=="jump" and n==8:
                points=[(4,x,.77)]
            if change=="swap" and n>=8:
                points=[(7,x,.2)]
            if change=="duplicate" and n==8:
                points.append((4,.2,.2))
            if change=="missing" and n==8:
                points=[]
            q.feed(points,tick)
        return q

    def test_shelf_link_is_not_a_release(self):
        q=self.path()
        self.assertEqual(q.count,1)
        self.assertEqual(len(q.evidence),1)
        self.assertEqual(q.evidence[0]["transition"],"different")
        self.assertIsNone(q.evidence[0]["physical_release"])

    def test_discontinuity_veto(self):
        for change in ("swap","duplicate","missing","timing","jump"):
            with self.subTest(change=change):
                self.assertEqual(self.path(change).evidence,[])

    def test_malformed(self):
        q=m.Pairing(m.ZONES)
        for tag,x,n in ((True,.5,1),(7,.5,True),(7,-1.,1),(110,.23,1),(8,float("nan"),1)):
            with self.assertRaises(ValueError):
                q.feed([(tag,x,.1)],n)

    def test_originals_and_new(self):
        self.assertEqual(verify(),24)
