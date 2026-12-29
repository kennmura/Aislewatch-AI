"""Geometry controls only. No video or labels."""
from dataclasses import replace
import unittest
from .gate import Surface,Calibration,Sample,assess


def fixture(kind="shelf",same=False):
    source=Surface("S1","shelf",(.04,.2,.26,.66),True)
    target=Surface("D",kind,(.64,.2,.94,.66),True)
    binding=("control","fixed","v1")
    cal=Calibration(*binding,(source,target),True)
    end=.16 if same else .76
    xs=[.10,.10,.21,.32,.43]+([.32,.21] if same else [.54,.65])+[end]*7
    rows=[]
    for i,x in enumerate(xs):
        held=1<=i<8
        box=(x,.40,x+.08,.50)
        hands=((x,.35,x+.04,.42),) if held else ((.4,.05,.50,.15),)
        rows.append(Sample(i,i/10,box,binding,"item",True,.95,True,False,held,hands,True,i==8))
    return rows,cal


def cases():
    rows,cal=fixture()
    a,d=cal.surfaces
    yield "same_shelf",*fixture(same=True),"S1"
    yield "different_shelf",rows,cal,"D"
    yield "fixed_basket",*fixture("basket"),"D"
    for kind in ("plate","bag","floor","cart"):
        yield kind,*fixture(kind),None
    for name,cur in (
        ("uncalibrated",replace(cal,calibrated=False)),
        ("stale",replace(cal,revision="v0")),
        ("camera",replace(cal,camera="other")),
        ("store",replace(cal,store="other")),
        ("unapproved",replace(cal,surfaces=(a,replace(d,approved=False)))),
        ("duplicate",replace(cal,surfaces=(a,d,d))),
        ("overlap",replace(cal,surfaces=(a,d,replace(d,id="extra",kind="plate")))),
        ("rim",replace(cal,surfaces=(a,replace(d,rect=(.8,.2,.94,.66))))),
        ("no_source",replace(cal,surfaces=(d,)))):
        yield name,rows,cur,None
    for name,i,kwargs in (
        ("id_change",4,dict(item="different")),
        ("conflict",5,dict(conflict=True)),
        ("not_unique",4,dict(unique=None)),
        ("not_observed",5,dict(observed=False)),
        ("no_box",5,dict(box=None)),
        ("box_nan",5,dict(box=(float("nan"),.1,.2,.3))),
        ("impossible_jump",3,dict(box=(.9,.8,.98,.9),hands=((.9,.8,.95,.88),))),
        ("weak_detection",8,dict(confidence=.1)),
        ("hidden_hand",11,dict(hand=None)),
        ("incomplete_hands",10,dict(coverage=False)),
        ("empty_hands",8,dict(hands=())),
        ("touch",9,dict(hands=((.7,.4,.76,.5),))),
        ("overlap_after_release",13,dict(hands=((.7,.4,.8,.5),))),
        ("second_hand",9,dict(hands=rows[9].hands+(rows[9].box,))),
        ("missing_release",8,dict(release_seen=False)),
        ("duplicate_release",10,dict(release_seen=True)),
        ("false_release",8,dict(release_seen=1)),
        ("regrasp",13,dict(hand=True,hands=(rows[13].box,))),
        ("time_reversal",8,dict(seconds=.5)),
        ("shift_after_dwell",13,dict(box=(.81,.4,.89,.5))),
        ("drift",10,dict(box=(.70,.4,.78,.5))),
        ("bad_box",8,dict(box=(.3,.4,.2,.42))),
        ("missed_contact",6,dict(hand=False,hands=rows[0].hands)),
        ("invalid_frame",4,dict(index=True)),
        ("timestamp_nan",4,dict(seconds=float("nan")))):
        changed=rows.copy()
        changed[i]=replace(rows[i],**kwargs)
        yield name,changed,cal,None
    yield "no_dwell",rows[:10],cal,None
    yield "short_dwell",rows[:12],cal,None
    yield "dwell_boundary",rows[:13],cal,"D"
    yield "missing_frame",rows[:5]+rows[6:],cal,None
    yield "long_gap",[replace(r,seconds=r.seconds+(.8 if i>=6 else 0))
                      for i,r in enumerate(rows)],cal,None
    yield "no_calibration",rows,None,None
    yield "empty",[],cal,None


class GateTests(unittest.TestCase):
    def test_default(self):
        rows,cal=fixture()
        for enabled in (False,None,1,"enabled"):
            self.assertEqual(assess(rows,cal,enabled=enabled).reasons,("disabled",))
        self.assertEqual(assess(rows,cal).state,"unresolved")

    def test_known_answers(self):
        for name,rows,cal,expected in cases():
            with self.subTest(name=name):
                out=assess(rows,cal,enabled=True)
                self.assertEqual(out.state,"unresolved")
                self.assertEqual(out.destination,expected,out.reasons)
                self.assertEqual(out.eligible_for_geometry_review,expected is not None)
                self.assertFalse(hasattr(out,"alert"))
                self.assertFalse(hasattr(out,"qualified"))


if __name__=="__main__":
    unittest.main()
