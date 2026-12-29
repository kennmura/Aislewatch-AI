from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import numpy as np
from . import window as w

class Net:
    def init(self,frame,box):
        assert not frame.flags.writeable


class History(TestCase):
    def setUp(self):
        self.times=[i/10 for i in range(5,160)]
        self.seed=dict(item_id="a",begin=.5,box=[.1,.1,.3,.3],seed_time=5.,proposal_end=5.)
        self.im=np.zeros((100,100,3),np.uint8)

    def jobs(self,times,seeds,check=lambda t:True):
        def frames(*args):
            for t in times:
                yield t,self.im.copy(),1/30
        def update(net,t,im,row):
            self.assertFalse(im.flags.writeable)
            row["points"].append([t])
            return check(t)
        report=[]
        with patch.object(w.p.nano,"frames",frames),patch.object(w.p.nano,"update",update),patch.object(
                w.cv,"TrackerNano_create",lambda _:Net()),patch.object(w.cv,"getNumThreads",lambda:1):
            output=w.replay(Path(__file__),16,10,None,seeds,report)
        return output["tracks"],report[0]

    def test_bound(self):
        tracks,m=self.jobs(self.times,[dict(self.seed,seed_time=10.2,proposal_end=10.2,begin=4.),self.seed])
        self.assertEqual(m["high"],79)
        self.assertEqual(m["chunks"],31)
        self.assertEqual(m["tracked_pixel_bytes"],79*self.im.nbytes)
        self.assertEqual([p[0] for p in tracks[0]["points"]],[i/10 for i in range(5,141)])
        self.assertEqual([p[0] for p in tracks[1]["points"]],[i/10 for i in range(35,160)])

    def test_one_loss(self):
        tracks,m=self.jobs(self.times,[self.seed],lambda t:4.8<t<5.3)
        self.assertEqual([p[0] for p in tracks[0]["points"]],[4.8,4.9,5.,5.1,5.2,5.3])
        self.assertEqual(m["max_forward"],0)

    def test_shared(self):
        jobs=[dict(self.seed,item_id=i,proposal_end=5.+i/10) for i in range(8)]
        data,m=self.jobs(self.times,jobs)
        self.assertEqual([d["item_id"] for d in data],list(range(8)))
        self.assertEqual([d["points"][-1][0] for d in data],[14.+i/10 for i in range(8)])
        self.assertEqual(m["max_forward"],8)

    def test_incomplete(self):
        for ts in (self.times[:-1],self.times[:8]+self.times[9:]):
            with self.assertRaises(ValueError):
                self.jobs(ts,[self.seed])
        with self.assertRaisesRegex(ValueError,"seed"):
            self.jobs(self.times,[dict(self.seed,seed_time=5.04)])
        with patch.object(w,"LIMIT",100000),self.assertRaisesRegex(ValueError,"limit"):
            self.jobs(self.times,[self.seed])
        with self.assertRaises(ZeroDivisionError):
            self.jobs(self.times,[self.seed],lambda t:1/0)
