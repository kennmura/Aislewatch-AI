"""Deterministic interaction tests. No training examples or performance evidence."""
import json
import runpy
from pathlib import Path
import unittest

import numpy as np

from .journey import Observation, Tracker, Zone, describe, equipment

A = Zone("first", "shelf", (0, .1, .25, .9))
B = Zone("display", "shelf", (.75, .1, 1, .9))
RED = (1, 0, 0)
BLUE = (0, 0, 1)


def bin_at(x=.5, kind="basket"):
    return Zone("store", kind, (x-.1, .1, x+.1, .9))


def box(x, y=.4):
    return (x-.05, y-.05, x+.05, y+.05)


def item(x, hand=True, *, y=.4, shade=RED, seed=None, score=.94):
    return Observation(box(x, y), shade, score, hand, seed)


def carry(*other):
    engine = Tracker([A, B, *other])
    engine.step(0, [item(.13, seed=A.id)], mobile=other)
    engine.step(.2, [item(.24)], mobile=other)
    engine.step(.4, [item(.35)], mobile=other)
    return engine


def place(engine, path, *, start=.6, mobile=None, shade=RED, y=.4):
    for i, x in enumerate(path):
        engine.step(start+i*.2, [item(x, i == 0, shade=shade, y=y)],
                    mobile=[] if mobile is None else [mobile(x)])


def result(engine):
    data = engine.result()
    assert not data["alerts_enabled"] and not data["commercial_release"]
    return json.loads(json.dumps(data, allow_nan=False))["tracks"]


class Journey(unittest.TestCase):
    def test_pinned_equipment_schema_against_independent_contract(self):
        contract = runpy.run_path(str(Path(__file__).resolve().parents[4]
                                      / "checks" / "placement_contract.py"))
        for label in range(13):
            obs = contract["Evidence"]("u", "u", True, True, True, True,
                                       class_id=label, schema=contract["SCHEMA"],
                                       approved_receptacle=True, inside_interior=True)
            expected = contract["propose"](obs, [])
            zone = equipment(contract["SCHEMA"], label, True, "store", bin_at().box)
            engine = carry(*([zone] if zone else []))
            place(engine, [.5]*4, mobile=(lambda x: zone) if zone else None)
            actual = result(engine)[0]["placement"]["kind"]
            self.assertEqual(expected, "open" if actual == "unresolved" else actual)
        self.assertIsNone(equipment("unverified", 5, True, "store", bin_at().box))
        self.assertIsNone(equipment(contract["SCHEMA"], 5, False, "store", bin_at().box))

    def test_return_anywhere_and_checkout_separate(self):
        for path, destination in [([.2]*4, A.id), ([.67, .8, .81, .8], B.id)]:
            engine = carry()
            place(engine, path)
            row, = result(engine)
            self.assertEqual(row["pickup"]["source"], A.id)
            self.assertEqual(row["placement"]["destination"], destination)
            self.assertEqual(row["placement"]["kind"], "shelf")
            self.assertAlmostEqual(row["placement"]["seconds"], .8)
            self.assertAlmostEqual(row["placement"]["confirmed_at"], 1.2)
            self.assertFalse(row["placement"]["alert"] or row["placement"]["verified"])
            self.assertNotIn("payment", row)

    def test_carry_in_and_restock_have_no_source_removal(self):
        engine = Tracker([A, B])
        place(engine, [.4, .7, .85, .85, .85])
        self.assertEqual(result(engine), [])

    def test_false_seed_on_incoming_held_product(self):
        engine = Tracker([A, B])
        for i, x in enumerate([.42, .30, .19, .16, .26, .42, .52]):
            engine.step(.15*i, [item(x, seed=A.id if i == 3 else None)])
        self.assertEqual(result(engine), [])
        engine = Tracker([A, B])
        for i, x in enumerate([.12, .13, .14, .24, .38]):
            engine.step(.15*i, [item(x, i >= 2, seed=A.id if i == 2 else None)])
        self.assertEqual(len(result(engine)), 1)

    def test_fast_repickup_observed_immediately_after_rest(self):
        engine = carry()
        place(engine, [.2, .17, .17, .17])
        for i, x in enumerate([.32, .49, .68, .78, .82, .82, .82]):
            engine.step(1.4+.2*i, [item(x, i < 4)])
        first, second = result(engine)
        self.assertEqual(first["product_id"], second["product_id"])
        self.assertEqual(second["placement"]["destination"], B.id)

    def test_basket_passing_stationary_item(self):
        engine = carry(bin_at())
        for i, x in enumerate([.36, .45, .48, .51, .54]):
            engine.step(.6+.2*i, [item(.5, i < 2)], mobile=[bin_at(x)])
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")

    def test_restock_without_departure(self):
        engine = Tracker([A, B])
        engine.step(2., [item(.85, False, seed=B.id)])
        for k in range(5):
            engine.step(2.1+k*.1, [item(.84)])
        self.assertEqual(result(engine), [])

    def test_pass_by_held_near_only_or_hand_unknown(self):
        for hand, x in [(True, .5), (False, .387), (None, .5)]:
            engine = carry(bin_at())
            engine.step(.6, [item(.5)], mobile=[bin_at()])
            for i in range(6):
                engine.step(.8+.2*i, [item(x, hand)], mobile=[bin_at()])
            self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")

    def test_confirm_separation_through_rest(self):
        engine = carry()
        for i, hand in enumerate([True, False, None, False, False, False]):
            engine.step(.6+.2*i, [item(.66 if not i else .81, hand)])
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")

    def test_wrong_appearance_cannot_close(self):
        engine = carry()
        engine.step(.6, [item(.66)])
        place(engine, [.82]*4, start=.8, shade=BLUE)
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")

    def test_relink_only_after_unique_short_gap_no_release_across_gap(self):
        engine = carry()
        engine.step(.5, [])
        engine.step(.6, [item(.48)])
        engine.step(.8, [item(.67)])
        place(engine, [.83]*4, start=1.)
        track, = result(engine)
        self.assertEqual(track["placement"]["destination"], B.id)
        self.assertIsNone(track["points"][3][1])
        self.assertEqual(engine.result()["stats"]["relinks"], 1)
        engine = carry()
        engine.step(.6, [item(.66)])
        engine.step(.8, [])
        for i in range(5):
            engine.step(1.+.2*i, [item(.83, False)])
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")
        engine = carry()
        place(engine, [.64, .81, .81, .81], start=1.2)
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")

    def test_separate_products_reverse_detector_order_and_handoff(self):
        engine = Tracker([A, B])
        for i, x in enumerate((.12, .25, .38, .59, .76, .82, .82, .82)):
            both = [item(x, i < 5, seed=A.id if not i else None),
                    item(1-x, i < 5, shade=BLUE, y=.6, seed=B.id if not i else None)]
            engine.step(.2*i, both[::-1] if i % 2 else both)
        rows = result(engine)
        self.assertEqual(len({r["item_id"] for r in rows}), 2)
        self.assertEqual({r["pickup"]["source"]: r["placement"]["destination"]
                          for r in rows}, {A.id: B.id, B.id: A.id})

    def test_indistinguishable_crossing_or_merged_box_is_disputed(self):
        for middle in [[item(.5)], [item(.49), item(.51)]]:
            engine = Tracker([A, B])
            for i, x in enumerate((.15, .28, .4)):
                engine.step(.2*i, [item(x, seed=A.id if not i else None),
                                   item(1-x, seed=B.id if not i else None)])
            engine.step(.6, middle)
            for i, x in enumerate((.65, .8, .8, .8, .8)):
                engine.step(.8+.2*i, [item(x, i < 2), item(1-x, i < 2)])
            rows = result(engine)
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r["placement"]["kind"] == "unresolved" for r in rows))
            self.assertGreater(engine.result()["stats"]["disputes"], 0)

    def test_equal_choices_for_one_product_are_never_broken_by_order(self):
        engine = carry()
        engine.step(.6, [item(.46, y=.335), item(.46, y=.465)])
        place(engine, [.65, .8, .8, .8], start=.8)
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")

    def test_moving_store_bin_then_removal_then_different_shelf(self):
        for kind in ("cart", "basket"):
            engine = carry(bin_at(kind=kind))
            place(engine, [.46, .48, .51, .54], mobile=lambda x: bin_at(x, kind))
            self.assertEqual(result(engine)[0]["placement"]["kind"], kind)
            engine.step(1.4, [item(.695)], mobile=[bin_at(.54, kind)])
            engine.step(1.6, [item(.79)], mobile=[bin_at(.54, kind)])
            self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")
            for i in range(3):
                engine.step(1.8+.2*i, [item(.81, False)], mobile=[bin_at(.54, kind)])
            self.assertEqual([e["kind"] for e in result(engine)[0]["events"]],
                             [kind, "reopen", "shelf"])

    def test_container_must_be_approved_and_seen_each_frame(self):
        engine = carry(bin_at())
        place(engine, [.5]*4)
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")
        with self.assertRaises(ValueError):
            Zone("personal", "bag", bin_at().box)
        with self.assertRaises(ValueError):
            engine.step(1.4, [], mobile=[Zone("foreign", "basket", bin_at().box)])
        with self.assertRaises(ValueError):
            engine.step(1.4, [], mobile=[bin_at(kind="cart")])

    def test_repeat_pickup_after_shelf_and_different_destination(self):
        engine = carry()
        place(engine, [.23, .15, .15, .15])
        for i, x in enumerate([.15, .27, .4, .61, .78, .82, .82, .82]):
            engine.step(1.4+.2*i, [item(x, i < 5, seed=A.id if not i else None)])
        first, second = result(engine)
        self.assertEqual(first["product_id"], second["product_id"])
        self.assertNotEqual(first["item_id"], second["item_id"])
        self.assertEqual(first["placement"]["destination"], A.id)
        self.assertEqual(second["placement"]["destination"], B.id)

    def test_invalid_and_duplicate_evidence(self):
        for invalid in ((0, 0), (0, -1), (0, float("nan"))):
            with self.assertRaises(ValueError):
                item(.4, shade=invalid)
        with self.assertRaises(ValueError):
            item(.4, "yes")
        engine = carry()
        for x in (.4, float("nan")):
            with self.assertRaises(ValueError):
                engine.step(x, [])
        with self.assertRaises(ValueError):
            engine.step(.6, [item(.5, seed="unknown")])
        engine.step(.6, [item(.5), item(.5)])
        self.assertEqual(result(engine)[0]["placement"]["kind"], "unresolved")

    def test_crop_descriptor_uses_product_only(self):
        img = np.zeros((32, 32, 3), np.uint8)
        img[8:24, 8:24, 2] = 255
        b = (.25, .25, .75, .75)
        red = describe(img, b)
        img[:8] = 255
        self.assertEqual(red, describe(img, b))
        img[8:24, 8:24] = (255, 0, 0)
        self.assertLess(np.dot(red, describe(img, b)), .5)
