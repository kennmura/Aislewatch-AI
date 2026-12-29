from unittest import TestCase
from . import context as c
from . import challenge as q
import json

class Window(TestCase):
    def prefix(self,keys=(9,),*,inside=True,out=True,votes=3):
        s=c.Monitor()
        for t in range(5):
            x=.17 if inside and t<4 or not out else .4
            pts=[(k,x,.22+i*.19) for i,k in enumerate(keys)]
            s.observe(t,[pts]*votes+[[]]*(3-votes),set())
        return s

    def test_multiple_and_redaction(self):
        s=self.prefix((9,10))
        s.observe(5,[[],[],[]],{9,10})
        s.observe(6,[[],[],[]],{9,10})
        self.assertEqual(s.records,[dict(reason="conflicting_positions",first=4,last=5)])
        s.finish()
        self.assertTrue(all(not a.units for a in s.shelves))
        with self.assertRaises(ValueError):
            s.observe(7,[[],[],[]],{9})

    def test_required(self):
        for options in [dict(inside=False),dict(out=False),dict(votes=1)]:
            s=self.prefix(**options)
            s.observe(5,[[],[],[]],{9})
            self.assertFalse(s.records)

    def test_two_views(self):
        s=self.prefix(votes=2)
        s.observe(5,[[(9,.45,.22)],[(9,.72,.67)],[]],set())
        self.assertEqual(len(s.records),1)

    def test_unrelated_or_missing(self):
        for conflicts in [{10},set()]:
            s=self.prefix()
            s.observe(5,[[],[],[]],conflicts)
            self.assertFalse(s.records)

    def test_no_resumption(self):
        s=self.prefix()
        with self.assertRaises(ValueError):
            s.observe(6,[[],[],[]],{9})
        self.assertTrue(s.ended)
        self.assertFalse(s.records)

    def test_no_repair(self):
        p=[(9,.30,.35)]
        self.assertEqual(q.reconcile([], [p,p],set()),[])
        self.assertEqual(q.reconcile(p,[p,[]],{9}),[])
        self.assertEqual(q.reconcile(p,[p,[(9,.65,.70)]],set()),[])
        self.assertEqual(q.reconcile(p,[p,[(10,.65,.70)]],set()),p)

    def test_same_sources(self):
        old=json.loads((q.HERE/"comparison.json").read_text())
        new=json.loads((q.HERE/"unassigned.json").read_text())
        self.assertEqual(new["baseline"],q.trial.digest(q.HERE/"comparison.json"))
        self.assertEqual(len(new["cases"]),15)
        self.assertEqual(new["generated"],True)
        for a,b in zip(old["controls"],new["cases"],strict=True):
            self.assertEqual(a["sha256"],b["source"])
            self.assertEqual(a["guard"]["continuous"],a["case"] in ("single","neighbor"))
            self.assertEqual(len(b["clips"]),int(a["case"] in ("copy","shadow")))
            for clip in b["clips"]:
                self.assertEqual(clip["record"],dict(reason="conflicting_positions",first=9,last=10))
                self.assertEqual((clip["start"],clip["count"]),(0,21))
