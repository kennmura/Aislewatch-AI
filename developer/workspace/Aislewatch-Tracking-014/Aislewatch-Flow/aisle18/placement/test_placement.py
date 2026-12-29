"""P18 evidence invariants, deterministic fixtures only."""
import json
from threading import Event
import unittest
import numpy as np

from aisle17.journey import VID_SCHEMA
from . import Tracker, Zone, Observation, contact, equipment
from .compare import A, B, BLUE, bin_at, box, finish, item, kind, lift, scenarios
from .frames import ProductFrames, Detection


class Placement(unittest.TestCase):
    def test_missing_or_switched_equipment_never_reopens_a_deposit(self):
        for typ in ("basket","cart"):
            for disappeared in (False,True):
                e = lift(bin_at(kind=typ))
                for i,x in enumerate([.46,.48,.51,.54]):
                    e.step(.6+.2*i,[item(x,i==0)],[bin_at(x,typ)])
                for i in range(4):
                    mobile = [] if disappeared and not i else [bin_at(.20,typ)]
                    e.step(1.4+.2*i,[item(.54)],mobile)
                row, = e.result()["tracks"]
                self.assertEqual([event["kind"] for event in row["events"]],[typ])

    def test_slow_bin_motion_without_merchandise_withdrawal(self):
        e = lift(bin_at())
        for i,x in enumerate([.46,.48,.51,.54]):
            e.step(.6+.2*i,[item(x,i==0)],[bin_at(x)])
        for i,x in enumerate([.47,.40,.33,.27]):
            e.step(1.4+.2*i,[item(.54)],[bin_at(x)])
        row, = e.result()["tracks"]
        self.assertEqual([event["kind"] for event in row["events"]],["basket"])

    def test_conflicting_new_source_is_not_a_return(self):
        e = lift()
        e.step(.6,[item(.64)])
        e.step(.8,[item(.84,seed=B.id)])
        finish(e,.84,1.)
        row, = e.result()["tracks"]
        self.assertEqual(row["placement"]["kind"],"unresolved")
        self.assertTrue(row["observations"][-1]["conflict"])

    def test_exclusion_during_regrasp(self):
        for n in (1,5):
            e = lift()
            e.step(.6,[item(.64)])
            e.step(.8,[item(.84)])
            finish(e,.84,1.)
            for i,x in enumerate([.84,.7,.55,.35,.14,.14,.14,.14]):
                e.step(1.6+.2*i,[item(x,i<5)],blocked=[box(x)] if i<n else [])
            self.assertEqual(len(e.result()["tracks"]),1)
            self.assertEqual(e.result()["tracks"][0]["placement"]["destination"],B.id)

    def test_exclusion_during_bin_withdrawal(self):
        for typ in ("basket","cart"):
            e = lift(bin_at(kind=typ))
            for i,x in enumerate([.46,.48,.51,.54]):
                e.step(.6+.2*i,[item(x,i==0)],[bin_at(x,typ)])
            for i,x in enumerate([.69,.81,.82,.82,.82]):
                e.step(1.4+.2*i,[item(x,i<2)],[bin_at(.54,typ)],blocked=[box(x)] if i<2 else [])
            row, = e.result()["tracks"]
            self.assertEqual([event["kind"] for event in row["events"]],[typ])

    def test_paired_predeclared_controls(self):
        self.assertEqual(scenarios(), {
            "no_contact_inside_shelf":"unresolved", "no_contact_inside_basket":"unresolved",
            "unknown_contact":"no pickup", "gap_400ms":"unresolved",
            "equipment_teleport":"unresolved", "same_colors_swapped_panels":"unresolved",
            "personal_bag_over_shelf":"unresolved", "return_same_shelf":"shelf",
            "return_different_shelf":"shelf", "moving_cart":"cart", "moving_basket":"basket",
            "stopped_under_held_cart":"unresolved","stopped_under_held_basket":"unresolved"})

    def test_dispense_requires_product_approach_under_transform(self):
        rng = np.random.default_rng(18091)
        for n in range(32):
            sx,sy = rng.uniform(.42,.95,2)
            u,v = rng.uniform(0,1-sx),rng.uniform(0,1-sy)
            def mapped(rect):
                l,t,r,b = rect
                if n & 1:
                    l,r=1-r,1-l
                if n & 2:
                    t,b=1-b,1-t
                if n & 4:
                    l,t,r,b=t,l,b,r
                return (u+sx*l,v+sy*t,u+sx*r,v+sy*b)
            def zone(z):
                return Zone(z.id,z.kind,mapped(z.box))
            for typ in ("basket","cart"):
                for carried in (True,False):
                    positions = [.46,.48,.51,.54,.54,.54] if carried else [.44,.4,.35,.35,.35,.35]
                    e = Tracker([zone(A),zone(B),zone(bin_at(kind=typ))])
                    for i,x in enumerate([.13,.24,.35]+positions):
                        p = x if carried or i<3 else .35
                        c = .5 if i<3 else x
                        e.step(.2*i,[Observation(mapped(box(p)),(1,0),.95,i<6,A.id if not i else None)],
                               [zone(bin_at(c,typ))])
                    self.assertEqual(kind(e),typ if carried else "unresolved")

    def test_contact_handoff(self):
        self.assertIsNone(contact([]))
        self.assertIsNone(contact([False,None]))
        self.assertTrue(contact([None,True]))
        self.assertFalse(contact([False,False]))
        with self.assertRaises(ValueError):
            contact([1])
        e = lift()
        e.step(.6, [item(.64)])
        for i, hands in enumerate(((True,False),(True,True),(False,True),(False,True))):
            e.step(.8+.2*i,[item(.84,contact(hands))])
        self.assertEqual(kind(e),"unresolved")
        finish(e,.84,1.6,contact((False,False)))
        self.assertEqual(kind(e),"shelf")
        self.assertEqual(e.result()["tracks"][0]["placement"]["seconds"],1.6)

    def test_unknown_hand_or_blocked_during_rest(self):
        for hand, blocked in ((None,()),(False,[box(.18)])):
            e = lift()
            e.step(.6,[item(.18)])
            e.step(.8,[item(.18,False)])
            e.step(1.,[item(.18,hand)],blocked=blocked)
            self.assertEqual(kind(finish(e,.18,1.2)),"unresolved")

    def test_repeated_pickup_after_any_shelf(self):
        e = lift()
        e.step(.6,[item(.64)])
        e.step(.8,[item(.84)])
        finish(e,.84,1.)
        for i,x in enumerate([.84,.7,.55,.35,.14,.14,.14,.14]):
            e.step(1.6+.2*i,[item(x,i<5)])
        a,b = e.result()["tracks"]
        self.assertEqual(a["product_id"],b["product_id"])
        self.assertNotEqual(a["item_id"],b["item_id"])
        self.assertEqual([a["placement"]["destination"],b["placement"]["destination"]],
                         [B.id,A.id])
        self.assertEqual(b["pickup"]["source"],B.id)

    def test_simultaneous_reversal(self):
        e = Tracker([A,B])
        for i,x in enumerate([.13,.24,.35,.58,.81,.81,.81,.81]):
            both = [item(x,i<5,seed=A.id if not i else None),
                    item(1-x,i<5,y=.66,shade=BLUE,seed=B.id if not i else None)]
            e.step(.2*i,both if i%2 else both[::-1])
        rows = e.result()["tracks"]
        self.assertEqual(len({r["product_id"] for r in rows}),2)
        self.assertEqual({r["pickup"]["source"]:r["placement"]["destination"] for r in rows},
                         {A.id:B.id,B.id:A.id})

    def test_merged_or_ambiguous_product(self):
        for obs in ([item(.5)],[item(.49),item(.51)]):
            e = Tracker([A,B])
            for i,x in enumerate([.13,.24,.38]):
                e.step(.2*i,[item(x,seed=A.id if not i else None),
                             item(1-x,seed=B.id if not i else None)])
            e.step(.6,obs)
            for i,x in enumerate([.65,.83,.83,.83,.83]):
                e.step(.8+.2*i,[item(x,i<2),item(1-x,i<2)])
            a,b = e.result()["tracks"]
            for row in (a,b):
                self.assertTrue(row["observations"][-1]["conflict"])
                self.assertEqual(row["placement"]["kind"],"unresolved")

    def test_short_loss_can_recover_but_never_implies_separation(self):
        e = lift()
        e.step(.5,[])
        e.step(.6,[item(.45)])
        e.step(.8,[item(.67)])
        e.step(1.,[item(.83)])
        finish(e,.83,1.2)
        row, = e.result()["tracks"]
        self.assertIsNone(row["points"][3][1])
        self.assertTrue(row["observations"][4]["relink"])
        self.assertEqual(row["placement"]["destination"],B.id)
        e = lift()
        e.step(.6,[item(.18)])
        e.step(.7,[])
        self.assertEqual(kind(finish(e,.18,.8)),"unresolved")

    def test_item_next_to_bin_and_basket_over_shelf(self):
        for x,cx in ((.38,.5),(.19,.19)):
            e = lift(bin_at())
            for i in range(7):
                e.step(.6+.2*i,[item(x,i<3)],mobile=[bin_at(cx)])
            self.assertEqual(kind(e),"unresolved")

    def test_shopping_bin_removed_reopened_then_shelf(self):
        for typ in ("basket","cart"):
            e = lift(bin_at(kind=typ))
            for i,x in enumerate([.46,.48,.51,.54]):
                scale = 1.+i*.03
                e.step(.6+.2*i,[item(x,i==0,scale=scale)],[bin_at(x,typ,scale=scale)])
            self.assertEqual(kind(e),typ)
            row, = e.result()["tracks"]
            first = row["observations"][-1]["relative"]
            for obs in row["observations"][-3:]:
                np.testing.assert_allclose(obs["relative"],first)
            for i,x in enumerate([.69,.81,.82,.82,.82]):
                e.step(1.4+.2*i,[item(x,i<2)],[bin_at(.54,typ)])
            row, = e.result()["tracks"]
            self.assertEqual([event["kind"] for event in row["events"]],[typ,"reopen","shelf"])
            self.assertEqual(row["placement"]["destination"],B.id)

    def test_moving_bin_without_matching_product_motion(self):
        e = lift(bin_at())
        for i,x in enumerate([.48,.49,.52,.54,.55,.55,.55]):
            e.step(.6+.2*i,[item(.5,i==0)],[bin_at(x)])
        self.assertEqual(kind(e),"unresolved")

    def test_missing_interior_cannot_resume_deposit(self):
        e = lift(bin_at())
        m = [bin_at()]
        e.step(.6,[item(.5)],m)
        e.step(.8,[item(.5,False)],m)
        e.step(1.,[item(.5,False)],[])
        self.assertEqual(kind(finish(e,.5,1.2,mobile=m)),"unresolved")

    def test_reject_unknown_equipment_and_blocked_source(self):
        self.assertIsNone(equipment(VID_SCHEMA,4,True,"custom",box(.5)))
        self.assertIsNone(equipment(VID_SCHEMA,5,False,"custom",box(.5)))
        e = Tracker([A,B])
        for i,x in enumerate([.13,.24,.35]):
            e.step(i*.2,[item(x,seed=A.id if not i else None)],blocked=[box(.13)])
        self.assertEqual(kind(e),"no pickup")
        with self.assertRaises(ValueError):
            e.step(.6,[],[bin_at()])

    def test_explicit_bounds(self):
        e = lift()
        with self.assertRaises(ValueError):
            e.step(.4,[])
        with self.assertRaises(ValueError):
            e.step(.6,[],blocked=[(0,0,0,0)])
        with self.assertRaises(OverflowError):
            e.step(.6,[],blocked=[box(.5)]*65)
        with self.assertRaises(OverflowError):
            e.step(.6,(item(.2) for i in range(1000000)))


class FrameInput(unittest.TestCase):
    def sequence(self, swap=False, unknown=False):
        e = ProductFrames([A,B])
        for i,x in enumerate([.13,.24,.35,.58,.81,.81,.81,.81]):
            frame = np.zeros((200,200,3),np.uint8)
            cx = round(x*200)
            flip = swap and i>=5
            frame[70:90,cx-10:cx,(2 if flip else 0)] = 255
            frame[70:90,cx:cx+10,(0 if flip else 2)] = 255
            obj = Detection(box(x),.94,(i<5,),A.id if not i else None)
            e.step(.2*i,frame,[obj],mobile=(),blocked=None if unknown and i==5 else ())
        return e.result()

    def test_bgr_orientation_and_coverage(self):
        for swap,unknown in ((False,False),(True,False),(False,True)):
            data = self.sequence(swap,unknown)
            row, = data["tracks"]
            self.assertEqual(row["placement"]["kind"],"unresolved" if swap or unknown else "shelf")
            self.assertFalse(data["invalid_session"] or data["alerts_enabled"]
                             or data["commercial_release"])
            self.assertEqual(data["unknown_coverage_frames"],int(unknown))
            self.assertNotIn("payment",json.dumps(data,allow_nan=False))

    def test_cancel_cut_or_geometry_change(self):
        stop = Event()
        stop.set()
        good = np.zeros((20,20,3),np.uint8)
        for frame,kw,exc in ((good,dict(cut=True),ValueError),
                             (good,dict(stop=stop),InterruptedError),
                             (good[:10],{},ValueError)):
            e = ProductFrames([A])
            e.step(0.,good,[],mobile=[],blocked=[])
            with self.assertRaises(exc):
                e.step(.1,frame,[],mobile=[],blocked=[],**kw)
            self.assertTrue(e.result()["invalid_session"])
            with self.assertRaises(RuntimeError):
                e.step(.2,good,[],mobile=[],blocked=[])
