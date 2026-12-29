from dataclasses import replace
from threading import Event
import unittest

from aisle20 import mobile
from aisle20.mobile.fixtures import fixture
from aisle20.stereo.fixtures import edit
from . import _normalize,review
from .fixtures import generate,make,VARIANTS


def replay(c,algorithm=review):
    return algorithm(*c.inputs(),source_sha256=c.e.data["source_sha256"])


class Recover(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Test only development trajectories. The fixed holdout is inspected from its saved rows.
        cls.tr=next(generate(211,1))
        cls.normal=make(cls.tr,"measured")

    def test_preserves_timing_residual_and_observations(self):
        c=self.normal
        rig,v,rate=_normalize(c.e.frames,c.rig,c.witness,None)
        self.assertAlmostEqual(rate,self.tr.rate,places=12)
        self.assertEqual(replace(rig,pulses=c.rig.pulses),c.rig)
        for f,old,new in zip(c.e.frames,c.witness,v,strict=True):
            self.assertEqual(replace(new,timestamp=old.timestamp),old)
            self.assertAlmostEqual(abs(new.timestamp-f.t),.00008/rate,places=10)
            self.assertNotEqual(new.timestamp,f.t)

    def test_same_placement_timing_and_link(self):
        for tr in generate(211,4):
            original=replay(make(tr,"constant"),mobile.review)
            adjusted=replay(make(tr,"measured"))
            self.assertEqual(adjusted["events"],original["events"])
            self.assertEqual(adjusted["state"],tr.kind)
            out=replay(make(tr,"withdrawal"))
            self.assertEqual(out["state"],"open")
            self.assertTrue(out["reopened"])
            self.assertEqual(out["events"][:1],original["events"])
            self.assertEqual(out["events"][1]["episode"],original["events"][0]["episode"])
            self.assertFalse(out["commercial_release"] or out["alerts_enabled"])
            self.assertIsNone(out["staff"])

    def test_no_geometric_or_temporal_fallback(self):
        for variant in VARIANTS[3:]:
            with self.subTest(variant=variant):
                out=replay(make(self.tr,variant))
                self.assertEqual((out["state"],out["events"],out["reopened"]),("open",[],False))

    def test_unsupported_old_clock_cases_stay_open(self):
        for variant in ("clock_drift","sync_drift"):
            c=fixture("basket",variant)
            self.assertEqual(replay(c)["state"],"open")
            self.assertEqual(replay(c)["events"],replay(c,mobile.review)["events"])

    def test_rate_requires_external_support(self):
        c=self.normal
        (x,y),(u,v),(a,b)=c.rig.pulses
        for pulses in (((x,y),(u,v+.001),(a,b)),((x,y),(u,v),(a,b+.1)),
                       ((x,y),(x,y),(a,b)),((x,y),(u,v),(a,float("nan")))):
            out=replay(replace(c,rig=replace(c.rig,pulses=pulses)))
            self.assertEqual(out["events"],[])
        w=edit(c.witness,3,timestamp=c.witness[3].timestamp+.001)
        self.assertEqual(replay(replace(c,witness=w))["reason"],"unverified_capture_time")

    def test_original_registration_source_and_bounds(self):
        c=self.normal
        self.assertEqual(review(*c.inputs(),source_sha256="0"*64)["events"],[])
        self.assertEqual(replay(replace(c,witness=c.witness*40))["events"],[])
        bad=edit(c.witness,1,secondary_mark=(.12,.34))
        self.assertEqual(replay(replace(c,witness=bad))["reason"],"bin_registration")
        stop=Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            review(*c.inputs(),source_sha256=c.e.data["source_sha256"],stop=stop)


if __name__=="__main__":
    unittest.main()
