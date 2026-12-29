"""Controlled item associations only. These tests do not measure recognition."""
import copy
import json
import unittest

from edge.item_fusion import fuse


def track(i, state="open", destination=None, **fields):
    return dict(dict(id=i, start=1., end=3., state=state, source="Bread",
                     destination=destination, signature=[.92,.08,0.], points=[]), **fields)


class Fusion(unittest.TestCase):
    def test_singletons_are_suggestions_only(self):
        self.assertEqual(fuse([[],[]]), [])
        rows=fuse([[track(1,"shelf","Bread"),track(2,"shelf","Drinks"),track(3,"basket","Cart")]])
        self.assertEqual([r["destination"] for r in rows], ["Bread","Drinks","Cart"])
        self.assertTrue(all(r["review_required"] and not r["verified"] for r in rows))
        self.assertTrue(all(len(r["members"])==1 for r in rows))

    def test_recovery_from_second_view_without_id_match_or_raw_appearance_export(self):
        views=[[track(7,end=1.8)], [track(2,"basket","Cart",start=1.2,signature=[88,12,0])]]
        original=copy.deepcopy(views)
        [r]=fuse(views)
        self.assertEqual(views,original)
        self.assertEqual(r["members"], [[0,7],[1,2]])
        self.assertEqual((r["state"],r["destination"],r["support"]), ("basket","Cart",1))
        self.assertEqual((r["start"],r["end"]), (1.,3.))
        self.assertNotIn("signature",r)
        self.assertNotIn("points",r)
        self.assertFalse(r["verified"])
        self.assertTrue(r["review_required"])
        json.dumps(r,allow_nan=False)

    def test_all_views_need_a_real_destination(self):
        [r]=fuse([[track(1)],[track(1)],[track(5)]])
        self.assertEqual((r["state"],r["destination"],r["support"]),("open",None,0))
        self.assertEqual(len(r["members"]),3)
        [r]=fuse([[track(1)],[track(2,"shelf","Drinks")],[],[track(1,"shelf","Drinks")]])
        self.assertEqual((r["state"],r["destination"],r["support"]),("shelf","Drinks",2))
        self.assertFalse(r["verified"])

    def test_no_bridging_different_source_time_or_appearance(self):
        for fields in [dict(source="Dairy"),dict(start=2.1),dict(signature=[0,0,1]),
                       dict(signature=[]),dict(signature=[0,0,0]),dict(signature=[1,0]),
                       dict(signature=None),dict(signature=[1,1,1])]:
            with self.subTest(fields=fields):
                rows=fuse([[track(1)],[track(1,"basket","Cart",**fields)]])
                self.assertEqual(len(rows),2)
                self.assertEqual(rows[0]["state"],"open")
                self.assertEqual(rows[0]["members"],[[0,1]])
        self.assertEqual(len(fuse([[track(1,end=1.3)],[track(7,start=1.4)]])),2)

    def test_distinct_products_same_moment_do_not_swap_or_duplicate(self):
        a,b=[1,0,0],[0,1,0]
        views=[[track(1,signature=a),track(2,signature=b)],
               [track(1,"shelf","Dairy",signature=b),track(2,"basket","Cart",signature=a)]]
        rows=fuse(views)
        self.assertEqual([(r["members"],r["destination"]) for r in rows],
                         [([[0,1],[1,2]],"Cart"),([[0,2],[1,1]],"Dairy")])
        self.assertEqual(rows,fuse([list(reversed(v)) for v in views]))

    def test_competition_and_transitive_chains_are_not_joins(self):
        # Two look-alikes in one view. Matching greedily would lose a pickup.
        rows=fuse([[track(1),track(2)],[track(4,"basket","Cart")],[track(6)]])
        self.assertEqual([r["members"] for r in rows],[[[0,1]],[[0,2]],[[1,4]],[[2,6]]])
        self.assertTrue(all(r["state"]=="open" and r["destination"] is None for r in rows))
        # A could match B and B could match C, but A cannot match C.
        rows=fuse([[track(1)],[track(2,start=1.6)],[track(3,"shelf","Drinks",start=2.2)]])
        self.assertEqual(len(rows),3)
        self.assertTrue(all(r["state"]=="open" for r in rows))

    def test_conflicts_cannot_be_outvoted_or_recovered(self):
        for other in [track(3,"shelf","Drinks"),track(3,"basket","Other cart"),
                      track(3,blocked=True),track(3,end=5.)]:
            with self.subTest(other=other):
                [r]=fuse([[track(1,"basket","Cart")],[track(2,"basket","Cart")],[other]])
                self.assertEqual((r["state"],r["destination"]),("open",None))
                self.assertFalse(r["verified"])
        [r]=fuse([[track(1,"basket","Bread")]])
        self.assertEqual(r["state"],"open")
        [r]=fuse([[track(1,"shelf","Drinks",blocked=True)]])
        self.assertEqual(r["state"],"open")

    def test_nearly_matching_alternative_vetoes_even_a_perfect_match(self):
        # A 0.90 similarity is weak but makes the other matching item ambiguous.
        rows=fuse([[track(1,signature=[1,0,0]),track(2,signature=[.81,.19,0])],
                   [track(1,"shelf","Drinks",signature=[1,0,0])]])
        self.assertEqual(len(rows),3)
        self.assertTrue(all(r["state"]=="open" and not r["support"] for r in rows))

    def test_observation_limits_and_short_tracks(self):
        for views in [[[track(i) for i in range(65)]],[[track(1,signature=[1]*4097)]]]:
            with self.assertRaises(ValueError):
                fuse(views)
        rows=fuse([[track(1,end=1.1)],[track(1,"shelf","Drinks")]])
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["state"],"open")

    def test_validate_before_matching(self):
        for views in [[],[[]]*5,[[track(1),track(1)]],[[track(1,start=4.)]],
                      [[track(1,end=float("nan"))]],[[track(1,signature=[1,float("inf")])]],
                      [[track(1,signature=[1,-.1])]],[[track(1,source="  ")]],
                      [[track(1,"basket")]],[[track(1,"open","Other")]],[[track(1,"paid","X")]]]:
            with self.subTest(views=views),self.assertRaises(ValueError):
                fuse(views)
