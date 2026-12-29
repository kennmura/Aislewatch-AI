from unittest import TestCase
import json
from .study import HERE,digest
from . import fixtures as f,exposure as e
import numpy as np

class Exposure(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=json.loads((HERE/"frozen.json").read_text())
        cls.report=json.loads((HERE/"comparison.json").read_text())
        cls.groups=cls.report["groups"]

    def test_frozen(self):
        self.assertTrue(self.report["generated"])
        self.assertFalse(self.report["commercial"])
        self.assertEqual(digest(HERE/"frozen.json"),self.report["frozen"])
        self.assertEqual(set(self.model["roles"]),{"fit","dev"})
        self.assertEqual(self.model["learned"],e.fit(self.groups["fit"]))
        self.assertEqual(self.model["fixed"],e.best(self.groups["dev"]))

    def test_separate(self):
        codes=set()
        clips=set()
        for role,n in [("fit",50),("dev",20),("audit",30)]:
            plans=f.ROLES[role]
            self.assertTrue(codes.isdisjoint(plans[1]))
            codes.update(plans[1])
            self.assertEqual(n,len(self.groups[role]))
            for row in self.groups[role]:
                self.assertNotIn(row["sha256"],clips)
                clips.add(row["sha256"])
        self.assertEqual(100,len(clips))

    def test_recompute(self):
        for role,rows in self.groups.items():
            for row in rows:
                self.assertEqual(e.predict(self.model["learned"],row["features"]),row["selected"])
            for p in (*e.NAMES,"learned"):
                totals=e.summarize(rows,p)
                self.assertEqual(totals,self.report["summary"][role][p])
                self.assertEqual(totals["positive"],len(rows)*4//10)
                self.assertEqual(totals["hits"]+totals["missed"],totals["visible"])

    def test_profile_does_not_encode_ids(self):
        a=bytes([96])*e.v.NBYTES
        for profile in e.NAMES:
            result=e.transformed(a,profile)
            self.assertEqual(len(set(result[:e.v.SIZE])),1)
            self.assertEqual(a[e.v.SIZE:],result[e.v.SIZE:])
        with self.assertRaises(ValueError):
            e.transformed(a,"guess")
        with self.assertRaises(ValueError):
            e.transformed(a[:-1],"global")

    def test_prefix(self):
        data=[bytes([64])*e.v.NBYTES]*e.v.FPS
        for bad in (data[:-1],data+data):
            with self.assertRaises(ValueError):
                e.features(bad)
        x=e.features(data)
        self.assertEqual(len(x),54)
        with self.assertRaises(ValueError):
            e.predict(self.model["learned"],np.full_like(x,np.nan))

    def test_unsafe_on_interruption(self):
        # A wrong pair is never positive credit, irrespective of readability.
        for role,rows in self.groups.items():
            for r in rows:
                for p in e.NAMES:
                    if r["scene"] in ("gap","exchange","duplicate","in_hand","stationary","empty"):
                        self.assertFalse(r[p]["exact"])
                        self.assertEqual(r[p]["unsafe"],int(any("seen" in action for _,action,_ in r[p]["route"])))
