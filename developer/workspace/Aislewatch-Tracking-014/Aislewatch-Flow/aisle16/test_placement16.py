"""Unit-level policy challenges. These are not measures of video accuracy."""
import json
import unittest

from .placement16 import Placement,Zone
LEFT = Zone("A", "shelf", (0., .20, .25, .65))
RIGHT = Zone("B", "shelf", (.75, .20, 1., .65))
BASKET = Zone("bin", "basket", (.40, .20, .60, .65))


def item(x, y=.40, w=.10):
    return (x - w / 2, y - .05, x + w / 2, y + .05)


def move(p, t, x, hand=None, score=.9, **kw):
    return p.update(t, "P", item(x), score, hand=hand, **kw)


def depart(*zones):
    p = Placement("P", (LEFT, *zones), source="A")
    move(p, 0, .10)
    move(p, .2, .20)
    move(p, .4, .32)
    return p


def settle(p, x):
    move(p, .6, x, True)
    move(p, .8, x, False)
    move(p, 1., x, False)
    return move(p, 1.2, x, False)


class PlacementPolicy(unittest.TestCase):
    def open_only(self, p):
        event = p.result()
        self.assertEqual(event["kind"], "unresolved")
        self.assertIsNone(event["destination"])
        self.assertFalse(event["alert"])
        self.assertFalse(event["verified"])

    def test_return_original_shelf_or_other_slot(self):
        for x in (.10, .18):
            p = depart(RIGHT)
            proposal, = settle(p, x)
            self.assertEqual((proposal["kind"], proposal["destination"]), ("shelf", "A"))
            self.assertEqual(move(p, 1.4, x), [])
            self.assertEqual(move(p, 1.6, .35, True), [])
            self.assertEqual(p.result(), proposal)

    def test_return_to_different_shelf_records_release_not_confirmation_box(self):
        p = depart(RIGHT)
        move(p, .6, .60, True)
        move(p, .8, .80, True)
        move(p, 1., .84, False)
        move(p, 1.2, .85, False, .65)
        self.open_only(p)
        event, = move(p, 1.4, .84, False)
        self.assertEqual(event["source"], "A")
        self.assertEqual(event["destination"], "B")
        self.assertEqual(event["item_id"], "P")
        self.assertEqual(event["seconds"], 1.)
        self.assertEqual(event["confirmed_at"], 1.4)
        self.assertEqual(event["confidence"], .65)
        self.assertEqual(event["stable_frames"], 3)
        self.assertEqual(event["box"], list(item(.84)))
        self.assertFalse(event["alert"] or event["verified"])
        self.assertEqual(json.loads(json.dumps(event, allow_nan=False)), p.result())
        event["box"][0] = 0.
        self.assertNotEqual(event, p.result())

    def test_basket_and_cart(self):
        for kind in ("basket", "cart"):
            p = depart(Zone("bin", kind, BASKET.box))
            proposal, = settle(p, .5)
            self.assertEqual((proposal["kind"], proposal["destination"]), (kind, "bin"))
            self.assertEqual(move(p, 1.4, .5, False), [])

    def test_explicit_release_with_unknown_hand_history(self):
        p = depart(BASKET)
        move(p, .6, .5, release=True)
        move(p, .8, .5)
        event, = move(p, 1., .5)
        self.assertEqual(event["kind"], "basket")

    def test_relative_stability_in_moving_cart(self):
        p = depart(Zone("bin", "cart", BASKET.box))
        for i in range(4):
            x = .5 + i * .10
            mobile = Zone("bin", "cart", (x - .1, .25, x + .1, .60))
            move(p, .6 + i * .2, x, i == 0, zones=[mobile])
        self.assertEqual(p.result()["kind"], "cart")

    def test_cart_passing_stationary_item_still_inside_bounds(self):
        p = depart(Zone("bin", "cart", BASKET.box))
        for i in range(4):
            x = .4 + i * .025
            mobile = Zone("bin", "cart", (x - .2, .25, x + .2, .60))
            move(p, .6 + i * .2, .5, i == 0, zones=[mobile])
        self.open_only(p)

    def test_no_release_for_hand_passing_or_unknown(self):
        for hand in (True, None, False):
            p = depart(BASKET)
            for i in range(5):
                move(p, .6 + i * .2, .5, hand)
            self.open_only(p)

    def test_no_credit_for_momentary_touch_or_hidden_release(self):
        p = depart(BASKET)
        move(p, .6, .5, True)
        move(p, .8, .5, None)
        for t in (1., 1.2, 1.4):
            move(p, t, .5, False)
        self.open_only(p)
        p = Placement("P", [LEFT])
        for i in range(6):
            move(p, i * .2, .1 + (i % 2) * .01, i == 1)
        self.open_only(p)

    def test_hold_duration_and_stability(self):
        p = depart(BASKET)
        move(p, .6, .5, True)
        for t in (.7, .8, .9, 1.):
            move(p, t, .5, False)
        self.open_only(p)
        move(p, 1.1, .5, False)
        self.assertEqual(p.result()["kind"], "basket")
        p = depart(BASKET)
        move(p, .6, .5, True)
        for i in range(4):
            move(p, .8 + i * .2, .47 + .02 * i, False)
        self.open_only(p)

    def test_unmonitored_or_ambiguous_or_partial(self):
        for p, x in [(depart(), .5), (depart(BASKET), .415),
                     (depart(BASKET, Zone("other", "shelf", BASKET.box)), .5),
                     (depart(BASKET, Zone("other", "cart", (.5, .2, .7, .65))), .5)]:
            self.assertEqual(settle(p, x), [])
            self.open_only(p)

    def test_missing_container_or_no_observed_entry(self):
        p = depart(BASKET)
        move(p, .6, .5, True, zones=[])
        for t in (.8, 1., 1.2):
            move(p, t, .5, False, zones=[BASKET])
        self.open_only(p)
        p = Placement("P", [BASKET])
        for i, x in enumerate((.45, .51, .55, .55, .55, .55)):
            move(p, .2 * i, x, i < 3)
        self.open_only(p)

    def test_withdrawal_reopens_then_other_shelf(self):
        p = depart(BASKET, RIGHT)
        settle(p, .5)
        self.assertEqual(move(p, 1.4, .51, True), [])
        self.assertEqual(move(p, 1.6, .68, True), [])
        event, = move(p, 1.8, .83, True)
        self.assertEqual(event["kind"], "reopen")
        self.open_only(p)
        for t in (2., 2.2, 2.4):
            move(p, t, .83, False)
        self.assertEqual(p.result()["destination"], "B")

    def test_container_lost_does_not_imply_withdrawal(self):
        p = depart(BASKET)
        settle(p, .5)
        for t in (1.4, 1.6, 1.8):
            self.assertEqual(move(p, t, .5, True, zones=[]), [])
        self.assertEqual(p.result()["kind"], "basket")

    def test_different_product_cannot_resolve_or_block(self):
        p = depart(BASKET)
        move(p, .6, .5, True)
        for i in range(5):
            self.assertEqual(p.update(.6 + .2 * i, "Q", item(.5), .95, release=True), [])
        self.open_only(p)
        for t in (.8, 1., 1.2):
            move(p, t, .5, False)
        self.assertEqual(p.result()["kind"], "basket")

    def test_breaks_require_unique_relink_and_fresh_release(self):
        for failure in (dict(observed=False), dict(conflict=True), dict(score=.49)):
            for relink, hand in ((False, True), (True, False), (True, True)):
                p = depart(BASKET)
                move(p, .6, .38, True)
                move(p, .8, .42, **failure)
                move(p, 1., .34, hand, relink=relink)
                for t in (1.2, 1.4, 1.6):
                    move(p, t, .5, False)
                if relink and hand:
                    self.assertEqual(p.result()["kind"], "basket")
                else:
                    self.open_only(p)

    def test_cannot_bridge_occlusion_during_rest(self):
        p = depart(BASKET)
        move(p, .6, .5, True)
        move(p, .8, .5, False)
        p.update(1., "P", None, 0., observed=False)
        move(p, 1.2, .5, False, relink=True, release=True)
        for t in (1.4, 1.6, 1.8):
            move(p, t, .5, False)
        self.open_only(p)

    def test_gap_cut_or_implausible_jump(self):
        for t0, x, relink in ((1.2, .5, True), (.80, .5, False), (.41, .6, False)):
            p = depart(BASKET)
            move(p, t0, x, True, relink=relink)
            for i in range(1, 5):
                move(p, t0 + .2 * i, .5, False)
            self.open_only(p)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            Zone("bag", "bag", BASKET.box)
        with self.assertRaises(ValueError):
            Placement("P", [LEFT, LEFT])
        p = depart(BASKET)
        for invalid in [dict(t=.4), dict(t=float("nan")), dict(t=.6, score=1.5),
                        dict(t=.6, zones=[RIGHT]), dict(t=.6, hand="0"),
                        dict(t=.6, zones=[Zone("bin", "cart", BASKET.box)])]:
            with self.assertRaises(ValueError):
                move(p, x=.5, **invalid)
        with self.assertRaises(ValueError):
            p.update(.6, "P", (.8, .5, .7, .9), .85)
        self.assertEqual(settle(p, .5)[0]["kind"], "basket")


if __name__ == "__main__":
    unittest.main()
