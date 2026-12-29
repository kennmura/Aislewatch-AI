from unittest import TestCase
from .crossfit import frozen_match


class SerializedObservations(TestCase):
    def test_tuples_are_arrays_on_disk(self):
        live=dict(blocked=[("p",.1)],tracks=[dict(points=[[.1,1.]])],elapsed_s=2.,peak_bytes=3)
        stored=dict(live,blocked=[["p",.1]])
        self.assertTrue(frozen_match(live,stored,dict(stored,elapsed_s=3.,peak_bytes=10)))
        self.assertFalse(frozen_match(live,stored,dict(stored,blocked=[])))
        self.assertFalse(frozen_match(live,stored,dict(stored,tracks=[])))
        self.assertFalse(frozen_match(live,dict(stored,blocked=[["q",.1]]),stored))
        self.assertFalse(frozen_match(dict(live,blocked=[["p",.1]]),stored,stored))
        self.assertFalse(frozen_match(live,dict(stored,elapsed_s=3.),stored))

    def test_no_implicit_coercion(self):
        data=dict(blocked=[],tracks=[],times=[.9])
        self.assertTrue(frozen_match(data,data,data))
        self.assertFalse(frozen_match(dict(data,times=(.9,)),data,data))
        self.assertFalse(frozen_match(data,data,dict(data,times=[.899999999])))
