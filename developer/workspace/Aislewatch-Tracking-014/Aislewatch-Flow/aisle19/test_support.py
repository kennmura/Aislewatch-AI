import unittest
from aisle18.replay import collisions
from . import support
from .test_boundary import route


class Consensus(unittest.TestCase):
    def test_cascade_keeps_neighbors(self):
        old = collisions([route("a",0,[.1,.1]),route("b",0,[.4,.4]),route("c",0,[.7,.7])])
        src = [route("a",0,[.3,.11]),route("b",0,[.3,.41]),route("c",0,[.1,.71])]
        rows,revoked = support.local(old,src)
        self.assertEqual(revoked,[("a",0),("b",0),("c",0)])
        self.assertEqual([r["points"][0] for r in rows],[r["points"][0] for r in old])
        self.assertEqual([r["points"][1] for r in rows],[r["points"][1] for r in src])

    def test_prior_dispute_stays(self):
        old = collisions([route("a",0,[.1]),route("b",0,[.1])])
        rows,_ = support.local(old,[route("a",0,[.1]),route("b",0,[.7])])
        self.assertEqual(rows[0]["disputes"],[0])

    def test_absent_reference_disables_vote(self):
        src = dict(route("a",0,[.1,.1]),proposal=0,disputes=[])
        dst = dict(route("a",0,[.2,.2]),proposal=0,disputes=[])
        options = support.options(src,dst,[{}])
        for k in ("mixture","frame_vote","path_vote"):
            self.assertEqual(options[k],src)

    def test_missing_or_changed_identity(self):
        src = route("a",0,[.1,.1])
        dst = route("b",0,[.1,.1])
        with self.assertRaises(ValueError):
            support.local([src],[dst])
        with self.assertRaises(ValueError):
            support.local([src],[route("a",0,[.1])])
