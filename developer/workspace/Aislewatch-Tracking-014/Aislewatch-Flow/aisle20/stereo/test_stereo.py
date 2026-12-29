"""No files, footage, network, camera or detection models."""
from dataclasses import replace
from threading import Event
import unittest

from aisle20.placement.fixtures import SOURCE
from . import review
from .compare import report
from .fixtures import clear,edit,paired
from .geometry import calibrate,product_depth


def check(e,r,w,**kw):
    return review(*e.inputs(),r,w,source_sha256=SOURCE,**kw)


class Stereo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measurements=report()
        cls.pairs=list(paired())

    def test_pairs(self):
        for pos,neg in zip(self.pairs[::2],self.pairs[1::2],strict=True):
            self.assertEqual(pos[0].inputs(),neg[0].inputs())
            self.assertEqual((pos[0].expected,neg[0].expected),("shelf","open"))
        out=self.measurements
        self.assertEqual(out["paired_counts"]["primary"],dict(accepted=2,withheld=8,supported_returns=1,false_placements=1))
        self.assertEqual(out["paired_counts"]["stereo"],dict(accepted=2,withheld=8,supported_returns=2,false_placements=0))
        self.assertEqual([(r["name"],r["destination"]) for r in out["pairs"] if r["stereo"]=="shelf"],
                         [("legitimate_slide","other"),("shelf_beside_basket","other")])

    def test_indistinguishable_pairs_stay_pending(self):
        for index in (0,2,8):
            a,b=self.pairs[index:index+2]
            self.assertEqual(a[1:],b[1:])
            self.assertEqual(check(*a),check(*b))
            self.assertEqual(check(*a)["state"],"open")

    def test_two_between_sample_observations_matter(self):
        (a,r,w),(b,s,v)=self.pairs[4:6]
        self.assertEqual(r,s)
        self.assertEqual(w[::3],v[::3])
        self.assertEqual([i for i in range(len(w)) if w[i]!=v[i]],[22,23])
        self.assertEqual(check(a,s,v)["reason"],"witness_jump")
        self.assertEqual(check(b,r,w)["state"],"shelf")
        for i in (22,23):
            self.assertEqual(check(a,r,edit(w,i,products=()))["state"],"open")

    def test_basket_projection_and_depth(self):
        (a,r,w),(b,s,v)=self.pairs[6:8]
        self.assertEqual(w,v)
        self.assertEqual(r.controls,s.controls)
        self.assertEqual(r.planes[:-1],s.planes[:-1])
        self.assertNotEqual(r.planes[-1].bounds,s.planes[-1].bounds)
        self.assertEqual(check(a,s,v)["reason"],"coincident_regions")
        # Survey and measured box must both agree. A changed depth alone is insufficient.
        changed=edit(s.planes,2,bounds=r.planes[-1].bounds)
        self.assertEqual(check(a,replace(s,planes=changed),w)["reason"],"zone_alignment")
        self.assertEqual(check(b,r,w)["state"],"shelf")

    def test_positive_depth_and_release_timing(self):
        e,r,w=clear()
        cameras,_,_=calibrate(r,e.zones)
        for i,f in enumerate(e.frames):
            self.assertAlmostEqual(product_depth(cameras,f.products[0].box,w[3*i].products[0]),1.,places=9)
        out=check(e,r,w)
        self.assertEqual((out["release"],out["confirmed_at"]),(.8,1.2))
        self.assertIs(out["commercial_release"],False)
        self.assertIs(out["alerts_enabled"],False)
        self.assertIs(out["research_only"],True)
        self.assertIsNone(out["staff"])

    def test_unsupported_cases_remain_open(self):
        rows=self.measurements["other_controls"]
        self.assertEqual(len({r["name"] for r in rows}),37)
        self.assertEqual(self.measurements["other_control_acceptances"],["clear"])
        for row in rows[1:]:
            self.assertEqual(row["stereo"],"open",row)
            self.assertIsNone(row["destination"])
        reasons={r["reason"] for r in rows}
        for expected in ("wrong_depth","witness_clock","clock_drift","source_alignment",
                         "zone_identity","zone_alignment","anchor_alignment","reused_anchor",
                         "common_viewpoint","reprojection","inconsistent_corners","witness_not_at_rest",
                         "ambiguous_witness","sample_coverage","equipment_changed"):
            self.assertIn(expected,reasons)

    def test_bounded_or_invalid_inputs(self):
        e,r,w=clear()
        for trial in (w*23,edit(w,23,timestamp=float("nan")),edit(w,2,products=((0,0,0,0),))):
            self.assertEqual(check(e,r,trial)["state"],"open")
        self.assertEqual(review(*e.inputs(),r,w,source_sha256="0"*64)["state"],"open")
        self.assertEqual(check(e,replace(r,check_points=None),w)["state"],"open")
        event=Event()
        event.set()
        with self.assertRaises(InterruptedError):
            check(e,r,w,stop=event)


if __name__=="__main__":
    unittest.main()
