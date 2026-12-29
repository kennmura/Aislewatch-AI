from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import numpy as np
from . import parallel as p


class Jobs(TestCase):
    def setUp(self):
        self.s=dict(item_id="a",seed_time=5.,proposal_end=5.,begin=.5,box=[.1,.1,.2,.2])
        self.times=[i/10 for i in range(5,160)]
        self.im=np.zeros((100,100,3),np.uint8)

    def test_range(self):
        self.assertEqual(p.span(self.s,16),(5,140))
        self.assertEqual(p.span(dict(self.s,seed_time=13.,proposal_end=13.),16),(56,159))
        for key,x in (("seed_time",16),("begin",6),("proposal_end",float("nan"))):
            with self.assertRaises(ValueError):
                p.span(dict(self.s,**{key:x}),16)
        with self.assertRaises(ValueError):
            p.span(dict(self.s,proposal_end=99),100)

    def run_jobs(self,times,jobs,fake):
        def frames(*_):
            for t in times:
                yield t,self.im,1/30
        log=[]
        with patch.object(p.nano,"frames",frames),patch.object(p.cv,"getNumThreads",lambda:1),patch.object(
                p,"directions",fake):
            result=p.replay(Path(__file__),16,10,None,jobs,log)
        return result["tracks"],log

    def test_order_and_bound(self):
        def fake(job,window,_):
            self.assertFalse(window[0][1].flags.writeable)
            return [job["item_id"],window[0][0],window[-1][0]]
        seeds=[dict(self.s,item_id=i,proposal_end=7-i/10) for i in range(10)]
        tracks,metrics=self.run_jobs(self.times,seeds,fake)
        self.assertEqual(tracks,[[i,.5,min(15.9,16-i/10)] for i in range(10)])
        self.assertLessEqual(metrics[0]["enqueued_peak"],4)

    def test_timing_and_worker_failure(self):
        def fail(*a):
            raise RuntimeError("tracker failed")
        for ts in (self.times[:-1],self.times[:5]+self.times[6:]):
            with self.assertRaises(ValueError):
                self.run_jobs(ts,[self.s],lambda *a: {})
        with self.assertRaises(RuntimeError):
            self.run_jobs(self.times,[self.s],fail)
        with patch.object(p,"BUDGET",10000),self.assertRaisesRegex(ValueError,"budget"):
            self.run_jobs(self.times,[self.s],fail)

    def test_no_seed(self):
        result,log=self.run_jobs(self.times,[],lambda *a:None)
        self.assertFalse(result)
        self.assertEqual(log[0]["tracked_pixel_bytes"],0)

    def test_two_directions_stop_on_first_lost_frame(self):
        class Dummy:
            def init(self,im,box):
                pass
        def update(tr,t,im,row):
            row["points"].append([t])
            return 4.8<t<5.3
        window=[(t,self.im) for t in self.times]
        with patch.object(p.cv,"TrackerNano_create",lambda _:Dummy()),patch.object(p.nano,"update",update):
            tr=p.directions(self.s,window,None)
            self.assertEqual([z[0] for z in tr["points"]],[4.8,4.9,5.,5.1,5.2,5.3])
            with self.assertRaises(ValueError):
                p.directions(self.s,window[:3],None)
