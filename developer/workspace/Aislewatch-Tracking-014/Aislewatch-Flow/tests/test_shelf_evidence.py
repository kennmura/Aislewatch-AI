"""Regression checks for action cues, independent of item confirmations."""
import unittest
import numpy as np
from edge import shelf_evidence as se, item_tracks
from tools.train_shelf_evidence import folds,fit,metrics
from test_item_tracks import frame, A, B, SHELVES


class ShelfReview(unittest.TestCase):
    def replay(self,frames):
        t=item_tracks.Tracker(SHELVES)
        for i,f in enumerate(frames):
            t.step(f,i)
        return t

    def test_shape_and_no_motion(self):
        t=self.replay([frame((A,0))]*27)
        self.assertEqual(len(t.evidence.history),3)
        self.assertEqual(t.evidence.vector().shape,(104,))
        self.assertIsNone(se.checks([t,t],[[],[]])[0])
        self.assertIsNone(se.checks([t],[[]])[0])

    def test_motion_head_leaves_item_unknown(self):
        t=self.replay([frame((A,0))]*5+[frame((B,1))]*4+[frame()]*5)
        result=t.evidence.cue()
        self.assertFalse(result["verified"])
        self.assertIn("seconds",result)
        self.assertNotIn("state",result)
        self.assertNotIn("destination",result)
        self.assertIn(result["source"],SHELVES)
        self.assertEqual(se.checks([t,t],[[{}],[]]),[None,None])

    def test_motion_gate_and_camera_order(self):
        head=dict(weights=[1.,0.],mean=[0.,0.],scale=[1.,1.],intercept=0.,threshold=0.)
        model={"single":head,"paired":head}
        self.assertIsNone(se.select([[1.,0.]],[0.],model))
        self.assertIsNone(se.select([[-3.,0.],[2.,1.]],[2.,1.],model))
        self.assertEqual(se.select([[2.,0.],[1.,1.]],[2.,1.],model),0)
        self.assertEqual(se.select([[1.,1.],[2.,0.]],[1.,2.],model),1)
        self.assertIsNone(se.select([[1.,0.],None],[1.,1.],model))

    def test_no_observation_after_cut(self):
        t=self.replay([frame((A,0))]*15+[bytes([240])*len(frame())])
        self.assertTrue(t.interrupted)
        self.assertEqual(se.checks([t],[[]]),[None])

    def test_fold_balance_and_head(self):
        labels=np.array([0]*10+[1]*131)
        a=folds(labels)
        self.assertEqual(np.bincount(a[:10]).tolist(),[2]*5)
        self.assertEqual(np.bincount(a[10:]).tolist(),[27,26,26,26,26])
        self.assertTrue(np.array_equal(folds(labels,10),folds(labels,10)))
        m=fit(np.stack((labels,labels),axis=1),labels)
        self.assertLess(se.predict([0.,0.],m),0)
        self.assertGreater(se.predict([1.,1.],m),0)
        self.assertEqual(metrics(labels,np.ones(len(labels)))['balanced'],.5)

    def test_shipped_model(self):
        model=se._model()
        for k in ["paired","single"]:
            self.assertEqual(len(model[k]['weights']),104)
            self.assertTrue(np.isfinite(se.predict(np.zeros(104),model[k])))


if __name__=="__main__":
    unittest.main()
