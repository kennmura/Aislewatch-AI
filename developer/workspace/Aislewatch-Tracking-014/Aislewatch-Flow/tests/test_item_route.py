"""Engineering checks for placement evidence. No real footage or accuracy estimates."""
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np
from PIL import Image

from edge import flow, journey, markers as m
from edge.db import Storage, stamp, uid
from edge.vision import W, H, NBYTES, VisionError

# Shelf 1 left, shelf 2 right, basket below shelf 1. Locations normalized to 16:9.
AREAS = [.10,.10,.30,.40, .60,.10,.30,.40, .10,.65,.30,.30]
A, MID, B = (.28,.27), (.50,.27), (.72,.27)
OUT, CART = (.28,.56), (.28,.78)


def scan(tracker, points, tag=12):
    events = []
    for tick, point in enumerate(points):
        event = tracker.step([] if point is None else [(tag,*point)], tick)
        if event:
            events.append(event)
    final = tracker.finish()
    if final:
        events.append(final)
    return events


class Placement(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Storage(tmp.name)
        self.store.initialize()
        with self.store.open(True) as db:
            flow.migrate(db)

    def observe(self, event, camera="shelves", live=True, when=None):
        eid, now = uid(), when or stamp()
        with self.store.open(True) as db:
            db.execute("""INSERT INTO events(id,camera_id,camera_name,kind,reason,created_at,
                duration,offset,tag_id) VALUES (?,?,?,?,?,?,8,?,?)""",
                (eid,camera,camera,event["kind"],event.get("reason","test"),now,
                 event.get("offset",0),event.get("tag_id")))
            result = flow.record(db,eid,event,live,now)
        return eid, result

    def see(self, kind, tag=12, **options):
        return self.observe(dict(kind=kind,tag_id=tag), **options)

    def details(self, eid):
        with self.store.open() as db:
            return flow.details(db,eid)

    def act(self, eid, action):
        with self.store.open(True) as db:
            rev = journey.describe(db,eid)["revision"]
            return journey.change(db,eid,action,"staff",rev)

    def test_same_shelf_new_position_cross_camera_return_and_repick(self):
        events = scan(m.Crossings("tag_shelf",AREAS[:4]),
                      [A]*3 + [MID]*3 + [(.32,.41)]*3)
        self.assertEqual([e["kind"] for e in events],["item_removed","item_returned"])
        first, _ = self.observe(events[0])
        self.assertEqual(self.details(first)["disposition"],"pending")
        self.observe(events[1])
        self.assertEqual(self.details(first)["disposition"],"shelf")
        second, _ = self.observe(events[0])
        self.assertNotEqual(first,second)
        other = scan(m.Crossings("tag_shelf",AREAS[4:8]),[MID]*3+[B]*3)
        sighting, result = self.observe(other[0],camera="another aisle")
        self.assertEqual((result["event_id"],result["disposition"]),(second,"shelf"))
        self.assertEqual(self.details(sighting)["unit_root"],second)
        self.assertEqual(len(self.details(first)["sightings"]),2)
        self.assertEqual(len(self.details(second)["sightings"]),2)
        with self.store.open() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE status='pending'").fetchone()[0],4)

    def test_one_import_places_in_basket_then_returns_to_different_shelf(self):
        points = [A]*3+[OUT]*3+[CART]*3+[OUT]*3+[MID]*3+[B]*3
        events = scan(m.Route(AREAS), points)
        self.assertEqual([e["kind"] for e in events],["item_removed","basket_transfer","item_returned"])
        self.assertIn("Shelf 2",events[-1]["reason"])
        first, _ = self.observe(events[0], live=False)
        self.assertIsNone(self.observe(events[1],camera="other import",live=False)[1])
        self.assertIsNone(self.observe(events[1],camera="live",live=True)[1])
        self.assertEqual(self.details(first)["disposition"],"pending")
        _, placed = self.observe(events[1], live=False)
        self.assertEqual(placed["disposition"],"basket")
        self.assertFalse(placed["alert"])
        self.assertIsNone(placed["payment_source"])
        _, returned = self.observe(events[2], live=False)
        self.assertEqual(returned["closed_reason"],"returned")
        self.assertEqual(len(self.details(first)["sightings"]),3)

    def test_basket_then_checkout_and_void_are_independent(self):
        eid,_ = self.see("item_removed")
        self.act(eid,"unclear")
        self.assertEqual(self.see("basket_transfer",camera="basket")[1]["disposition"],"basket")
        self.assertIsNone(self.details(eid)["payment_source"])
        at_register = self.act(eid,"checkout")
        self.assertEqual(at_register["disposition"],"basket")
        with self.store.open(True) as db:
            journey.change(db,eid,"bind","owner",at_register["revision"],sku="SKU1",item_ref="unit12:pickup1")
            args = dict(sku="SKU1",item_ref="unit12:pickup1",line_id="receipt1:line2")
            self.assertEqual(journey.pos(db,"paid","register",**args)["closed_reason"],"paid")
            voided = journey.pos(db,"void","register",**args)
            self.assertEqual((voided["stage"],voided["disposition"]),("monitoring","basket"))

    def test_staff_can_confirm_or_correct_when_marker_is_not_visible(self):
        eid,_ = self.see("interaction_ml",None)
        self.assertEqual(self.details(eid)["priority"],"normal")
        self.assertFalse(self.details(eid)["has_item"])
        self.assertIsNone(self.details(eid)["disposition"])
        self.assertEqual(self.act(eid,"removed")["disposition"],"pending")
        self.assertEqual(self.act(eid,"basket")["disposition"],"basket")
        self.assertEqual(self.act(eid,"placement_unclear")["disposition"],"pending")
        self.assertEqual(self.act(eid,"returned")["disposition"],"shelf")
        self.assertEqual(self.act(eid,"reopen")["disposition"],"pending")

    def test_ordinary_import_needs_explicit_unit_before_basket(self):
        eid,_ = self.see("zone_activity",None,live=False)
        with self.assertRaises(journey.JourneyError):
            self.act(eid,"basket")
        self.act(eid,"removed")
        placed = self.act(eid,"basket")
        self.assertEqual(placed["disposition"],"basket")
        self.assertFalse(placed["alert"])
        self.assertEqual(self.act(eid,"returned")["disposition"],"shelf")

    def test_wrong_ambiguous_stale_and_missing_item_cannot_clear(self):
        eid,_ = self.see("item_removed")
        for kind, tag in [("basket_transfer",14),("item_returned",None),
                          ("hand_to_bag",12),("shelf_change",12)]:
            self.assertIsNone(self.see(kind,tag)[1])
        self.assertEqual(self.details(eid)["disposition"],"pending")
        duplicate,_ = self.see("item_removed")
        self.assertIsNone(self.see("item_returned")[1])
        self.act(duplicate,"returned")
        self.assertIsNone(self.see("basket_transfer")[1])
        newest,_ = self.see("item_removed")
        self.assertIsNone(self.see("item_returned")[1])
        self.assertEqual(self.details(newest)["disposition"],"pending")
        self.assertEqual(self.details(eid)["disposition"],"pending")
        self.see("item_removed",31,when=stamp(time.time()-1300))
        self.assertIsNone(self.see("basket_transfer",31)[1])

    def test_no_destination_for_loss_motion_or_first_appearance(self):
        for points in [[A]*3+[MID]*3+[None]*2+[B]*5,
                       [A]*3+[MID]*3+[(.65,.27),(.72,.27),(.80,.27)]+[None]*2,
                       [A]*3+[OUT]*3+[CART]*2,
                       [A]*3+[OUT]*3+[None]*3+[CART]*3]:
            with self.subTest(points=points):
                events = scan(m.Route(AREAS),points)
                self.assertEqual([v["kind"] for v in events],["item_removed"])

    def test_old_sales_do_not_block_new_pickup_after_multiple_returns(self):
        first,_ = self.see("item_removed")
        self.act(first,"paid")
        second,_ = self.see("item_removed")
        self.act(second,"paid")
        _,returned = self.see("item_returned",camera="shelf B")
        self.assertEqual((returned["event_id"],returned["disposition"]),(second,"shelf"))
        third,_ = self.see("item_removed",camera="shelf B")
        self.assertEqual(self.see("item_returned",camera="shelf C")[1]["event_id"],third)
        newest,_ = self.see("item_removed",camera="shelf C")
        _,placed = self.see("basket_transfer",camera="basket D")
        self.assertEqual((placed["event_id"],placed["disposition"]),(newest,"basket"))
        self.assertEqual(self.details(first)["closed_reason"],"paid")
        self.assertEqual(len(self.details(first)["sightings"]),1)

    def test_paid_latest_never_masks_an_unresolved_duplicate(self):
        open_item,_ = self.see("item_removed")
        paid,_ = self.see("item_removed",camera="another view")
        self.act(paid,"paid")
        self.assertIsNone(self.see("item_returned",camera="shelf B")[1])
        self.assertEqual(self.details(open_item)["disposition"],"pending")
        self.assertEqual(self.details(paid)["closed_reason"],"paid")

    def test_paid_import_preserves_manual_settlement_and_tracks_later_placement(self):
        eid,_ = self.see("item_removed",live=False)
        self.act(eid,"paid")
        _,placed = self.see("basket_transfer",live=False)
        self.assertEqual((placed["closed_reason"],placed["disposition"]),("paid","basket"))
        _,returned = self.see("item_returned",live=False)
        self.assertEqual((returned["disposition"],returned["payment_source"]),("shelf","manual"))
        self.assertEqual(returned["stage"],"closed")
        self.assertIsNone(self.see("exit_crossing",live=False)[1])

    def test_visible_slow_slide_qualifies_only_when_the_unit_settles(self):
        # Continue moving for longer than the uncertain-boundary allowance.
        walk = [(x/100,.27) for x in range(62,85,2)]
        points = [A]*3+[MID]*3+walk
        self.assertEqual([e["kind"] for e in scan(m.Route(AREAS),points)],["item_removed"])
        events = scan(m.Route(AREAS),points+[walk[-1]]*3)
        self.assertEqual([e["kind"] for e in events],["item_removed","item_returned"])
        self.assertIn("Shelf 2",events[1]["reason"])

    def test_partial_second_view_does_not_resolve_until_verified_crossing(self):
        eid,_ = self.see("item_removed",camera="shelf A")
        for view in [[B]*6,[MID]*3+[None]+[B]*3,[MID]*3+[B]*2]:
            self.assertEqual(scan(m.Crossings("tag_shelf",AREAS[4:8]),view),[])
        self.assertEqual(self.details(eid)["disposition"],"pending")
        event = scan(m.Crossings("tag_shelf",AREAS[4:8]),[MID]*3+[B]*3)[0]
        self.assertEqual(self.observe(event,camera="shelf B")[1]["disposition"],"shelf")

    def test_adjacent_rectangles_emit_ordered_transfer_on_final_frame(self):
        adjacent = [.1,.1,.3,.4, .4,.1,.3,.4]
        events = scan(m.Route(adjacent), [A]*3+[MID]*3)
        self.assertEqual([v["kind"] for v in events],["item_removed","basket_transfer"])
        self.assertEqual(events[0]["offset"],events[1]["offset"])
        first,_ = self.observe(events[0],live=False)
        self.assertEqual(self.observe(events[1],live=False)[1]["event_id"],first)

    def test_destination_layout_rejects_overlaps_and_bad_counts(self):
        self.assertTrue(m.valid_route(AREAS))
        for zones in [[],AREAS[:4],AREAS[:4]*2,AREAS+[.70,.90,.15,.20],
                      AREAS+[.01,.90,.04,.06],AREAS*3]:
            with self.assertRaises(VisionError):
                m.Route(zones)

    @unittest.skipUnless(m.available(), "OpenCV ArUco is required for the image path.")
    def test_rendered_marker_decode_through_tracking_and_inbox(self):
        # A static marker translated over a plain canvas. It only exercises wiring.
        png = self.store.home/"unit12.png"
        m.print_marker(12,png)
        with Image.open(png) as image:
            tile = image.resize((64,64),Image.Resampling.NEAREST)
        detector = m.Markers("tag_route", AREAS)
        points = [A]*3+[MID]*3+[B]*3+[MID]*3+[OUT]*3+[CART]*3
        observed = []
        for index,(x,y) in enumerate(points):
            plane = Image.new("L",(W,H),255)
            plane.paste(tile,(round(x*W)-32,round(y*H)-32))
            raw = np.asarray(plane,dtype=np.uint8).tobytes()+bytes([128])*(NBYTES-W*H)
            if event := detector.step(raw,index):
                observed.append(self.observe(event,live=False))
        self.assertIsNone(detector.finish())
        self.assertEqual(len(observed),4)
        first, second = observed[0][0], observed[2][0]
        self.assertEqual(self.details(first)["disposition"],"shelf")
        self.assertEqual(self.details(second)["disposition"],"basket")
        self.assertEqual(self.details(observed[1][0])["unit_root"],first)
        self.assertEqual(self.details(observed[3][0])["unit_root"],second)
