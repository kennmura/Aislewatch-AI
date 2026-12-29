from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import numpy as np
from . import queue as q

class Net:
    def init(self,frame,box):
        assert not frame.flags.writeable
        self.tick=None

class Queue(TestCase):
    def setUp(self):
        self.ticks=[v/10 for v in range(5,200)]
        self.seed=dict(item_id=1,seed_time=8.,proposal_end=8.,begin=1.,box=[.1,.1,.3,.3])

    def invoke(self,method,seeds,cut=lambda t:True,ticks=None):
        def frames(*args):
            for t in self.ticks if ticks is None else ticks:
                yield t,np.zeros((40,40,3),np.uint8),1/30
        def update(net,t,frame,row):
            self.assertFalse(frame.flags.writeable)
            row["points"].append([t,net.tick])
            net.tick=t
            return cut(t)
        report=[]
        with patch.object(q.p.nano,"frames",frames),patch.object(q.p.nano,"update",update),patch.object(
                q.cv,"TrackerNano_create",lambda _:Net()),patch.object(q.cv,"getNumThreads",lambda:1):
            out=method(Path(__file__),20,10,None,seeds,report)
        return out["tracks"],report[0]

    def test_equivalent(self):
        seeds=[dict(self.seed,item_id=i,proposal_end=8+i/10) for i in range(10)]
        seeds.extend([dict(self.seed,item_id=13,seed_time=19.9,proposal_end=19.9),
                      dict(self.seed,item_id=12,seed_time=.5,begin=0,proposal_end=.5)])
        ref=self.invoke(q.w.replay,seeds)[0]
        with patch.object(q,"LIMIT",75*40*40*3):
            got,log=self.invoke(q.replay,seeds)
        self.assertEqual(ref,got)
        self.assertLessEqual(log["peak_frames"],75)
        self.assertLessEqual(log["job_peak"],4)
        self.assertGreater(log["segments"],len(seeds)*2)

    def test_stop(self):
        for boundary in (8.1,11.9,12.,12.1,16.1):
            stop=lambda t:6<t<boundary
            before=self.invoke(q.w.replay,[self.seed],stop)[0]
            after=self.invoke(q.replay,[self.seed],stop)[0]
            self.assertEqual(before,after)
            self.assertEqual(after[0]["points"][-1][0],boundary)

    def test_incomplete(self):
        for t in (self.ticks[:-1],self.ticks[:60]+self.ticks[61:]):
            with self.assertRaises(ValueError):
                self.invoke(q.replay,[self.seed],ticks=t)
        with self.assertRaisesRegex(ValueError,"seed"):
            self.invoke(q.replay,[dict(self.seed,seed_time=8.03)])
        with patch.object(q,"LIMIT",1),self.assertRaisesRegex(ValueError,"limit"):
            self.invoke(q.replay,[self.seed])
        with self.assertRaises(ZeroDivisionError):
            self.invoke(q.replay,[self.seed],lambda t:1/0)
        self.assertEqual(self.invoke(q.replay,[])[0],[])
