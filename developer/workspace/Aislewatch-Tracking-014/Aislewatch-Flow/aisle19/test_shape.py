import unittest
import numpy as np
from . import shape,refine


class Geometry(unittest.TestCase):
    def test_constant(self):
        y = np.array([[0,0,0,0],[0,0,0,0]],np.float32)
        self.assertEqual(shape.measure(y,y),shape.measure(y,y[0]))
        self.assertEqual(shape.measure(y,y[0])["mean"],1)

    def test_zero_identity(self):
        box = [.1,.1,.2,.4]
        np.testing.assert_allclose(refine.corrected(box,np.zeros(4)),box)
        np.testing.assert_allclose(refine.corrected(box,np.array([0,.5,0,0])),[.1,.25,.2,.55])
        np.testing.assert_allclose(refine.corrected(box,np.log([1,1,2,1])),[.05,.1,.25,.4])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            refine.corrected([0,0,.1,.1],[0,0,np.nan,0])
        with self.assertRaises(ValueError):
            shape.patch(np.zeros((60,60,3)),[1,2,1,4])
        self.assertEqual(refine.corrected([0,0,.1,.1],np.array([-3.,0,0,0])),[None]*4)

    def test_absent_frame(self):
        data = [{"item_id":"id","points":[[.1,None,None,None,None,0]]}]
        self.assertEqual(refine.adjust(data,{}),data)

    def test_partitions(self):
        keys = sum(shape.FAMILIES.values(),[])
        self.assertEqual(len(set(keys)),21)
        for label in ["diagnostic","calibration","validation"]:
            with self.assertRaises(ValueError):
                shape.batch(label,[True])
