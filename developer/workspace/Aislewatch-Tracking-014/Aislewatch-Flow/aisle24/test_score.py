import unittest
from .score import validate


class Receipts(unittest.TestCase):
    def setUp(self):
        self.row=dict(samples=1295,chunks=259,high=79,tracks=16,job_peak=4,max_forward=3,
                      tracked_pixel_bytes=148267200,peak_bytes=601000000,
                      elapsed_s=30.,max_barrier_s=.8,barrier_compute_s=21.3)

    def test_consistent(self):
        validate([self.row],130)
        validate([dict(self.row,samples=1245,chunks=249)],125)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            validate([],130)
        for name,x in [("samples",1294),("high",78),("chunks",260),("job_peak",34),
                       ("max_forward",17),("tracked_pixel_bytes",1),("tracks",True),
                       ("peak_bytes",120000000),("max_barrier_s",float("nan")),
                       ("elapsed_s",float("inf")),("barrier_compute_s",30.1)]:
            with self.subTest(field=name),self.assertRaises(ValueError):
                validate([dict(self.row,**{name:x})],130)
