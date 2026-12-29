from unittest import TestCase
from . import check as c

class Check(TestCase):
    def setUp(self):
        self.row=dict(samples=1295,tracks=1,segments=4,peak_frames=75,job_peak=2,
                tracked_pixel_bytes=75*920*680*3,peak_bytes=300000000,waits=1,elapsed_s=3.,
                max_wait_s=.5,blocked_s=.5)

    def test_stats(self):
        c.steps([self.row],130,[self.row])
        for key,value in (("samples",1294),("tracks",True),("segments",1),("peak_frames",10),
                ("job_peak",5),("waits",5),("blocked_s",.4),("elapsed_s",float("nan")),
                ("max_wait_s",-1),("peak_bytes",0),("tracked_pixel_bytes",1)):
            with self.subTest(field=key),self.assertRaises(ValueError):
                c.steps([dict(self.row,**{key:value})],130,[self.row])

    def test_missing_step(self):
        for rows in ([],[self.row,self.row]):
            with self.assertRaises(ValueError):
                c.steps(rows,130,[self.row])
