"""Short input and bounded circular history checks. No storage outside temporary fixtures."""
from pathlib import Path
import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
from threading import Event
from . import context as q, clips as c, short as d, replay as r,batch as b


def late(mode,stop):
    if mode not in ("complete","eof"):
        raise ValueError("Generated only")
    for i in range(220):
        yield c.frame([(7,c.A),(27,c.C)],i)
    for i,sample in enumerate(c.schedule("long")):
        if i==(80 if mode=="complete" else 20):
            break
        yield c.frame(sample,i+220)


def restart(mode,stop):
    for i,obs in enumerate(list(c.schedule("ordinary"))[12:]):
        yield c.frame(obs,i)


class Interrupt(TestCase):
    def setUp(self):
        self.old=q.load(q.HERE/"before.json")
        self.new=q.load(q.HERE/"after.json")["results"]

    def test_registered(self):
        q.assess(self.old,self.new)
        for name in ("eof","read_error"):
            self.assertEqual([item[2] for item in self.old[name]["clips"]],[13,18])
            self.assertEqual([item[2] for item in self.new[name]["clips"]],[20,20])

    def test_unchanged_complete(self):
        self.assertEqual(self.new["complete"]["clips"],self.old["complete"]["clips"])
        for key in ("cancel","write_error"):
            self.assertEqual(self.new[key]["writes"],self.old[key]["writes"])
            self.assertTrue(all(k.startswith("short_") for k in self.new[key]["status"]))

    def test_unfinished_no_credit(self):
        for bad in ("status","clips","held"):
            rows=deepcopy(self.new)
            row=rows["eof"]
            if bad=="status":row[bad]=["window_complete"]*2
            if bad=="clips":row[bad][0][2]-=1
            if bad=="held":row[bad]=0
            with self.assertRaises(ValueError):
                q.assess(self.old,rows)

    def test_rollover(self):
        with patch.object(d,"generate",late):
            before=d.run("eof")
            short=q.one("eof")
            full=q.one("complete")
        self.assertEqual(before["read"],240)
        self.assertEqual(short["status"],["short_eof","short_eof"])
        self.assertEqual(short["held"],c.v.HISTORY)
        self.assertEqual(full["held"],c.v.HISTORY)
        self.assertEqual(full["read"],300)
        self.assertEqual(full["status"],["window_complete"]*4)
        self.assertEqual([r[1:3] for r in short["clips"]],[[179,61],[184,56]])
        self.assertEqual([r[1:3] for r in full["clips"]],[[179,75],[184,75],[191,75],[195,75]])
        for new,old in zip(short["clips"],before["clips"],strict=True):
            self.assertLess(new[1],old[1])
            self.assertEqual(new[1]+new[2],240)
            self.assertEqual(new[0],old[0])
        print("Late input",before["clips"],short["clips"],full["clips"])

    def test_session_boundary(self):
        guard=q.Context()
        with patch.object(d,"generate",restart):
            row=d.run("complete",guard)
        self.assertFalse(row["clips"])
        with self.assertRaises(ValueError):
            d.run("complete",guard)

    def test_bad_replacement(self):
        # The earlier 13 and 18 frame clips survive even if the replacement is corrupt.
        encode=c.v._encode
        def fail(images,path):
            if len(images)==20:
                Path(path).write_bytes(b"malformed")
            else:
                return encode(images,path)
        with patch.object(c.v,"_encode",fail):
            after=q.one("eof")
        self.assertEqual([row[2] for row in after["clips"]],[13,18])
        self.assertEqual(after["status"],["short_write"]*2)
