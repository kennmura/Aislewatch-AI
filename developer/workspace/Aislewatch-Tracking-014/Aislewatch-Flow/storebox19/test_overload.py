import unittest
from .overload import LocalDrain,trial
from .timeline import Tick,SessionLost


class Recovery(unittest.TestCase):
    def overloaded(self):
        c=LocalDrain(0)
        for i in range(10):
            _,r=c.step(Tick(i,200*i,200*i),200*i)
        status,_=c.step(Tick(10,600,600),2000)
        self.assertEqual(status,"overload")
        self.assertEqual(c.state,"draining")
        return c,r

    def test_comparison(self):
        left,right=trial()
        self.assertEqual((left["first_recovery"],left["ready"]),(178,180))
        self.assertEqual((right["first_recovery"],right["ready"]),(None,298))

    def test_reopen_after_fresh_boundary_only(self):
        c,r=self.overloaded()
        self.assertEqual(c.step(Tick(11,2000,2000),2200),("dropped",None))
        self.assertEqual(c.step(Tick(12,2400,2400),2400),("reset",None))
        self.assertNotEqual(c.generation,r.generation)
        for n in range(13,16):
            status,next_r=c.step(Tick(n,n*200,n*200),n*200)
            self.assertEqual(status,"ready" if n==15 else "warming")
        with self.assertRaisesRegex(SessionLost,"revoked"):
            c.gate.apply(r,3000,lambda:self.fail("old decoder"))
        self.assertTrue(c.gate.apply(next_r,3000,lambda:True))

    def test_drain_is_bounded_and_terminates(self):
        c,_=self.overloaded()
        for n in range(1,151):
            self.assertEqual(c.step(Tick(n,0,0),2000+n*200)[0],"dropped")
        with self.assertRaisesRegex(SessionLost,"drain_timeout"):
            c.step(Tick(151,0,0),32200)
        with self.assertRaisesRegex(SessionLost,"closed"):
            c.step(Tick(1,32400,32400),32400)

    def test_transport_and_timestamp_loss_escalate(self):
        for marker,now,reason in [(None,2200,"metadata"),(Tick(11,0,2300),2200,"clock_origin"),
            (Tick(11,0,1800),1900,"host_clock"),(Tick(11,0,3200),3200,"silence")]:
            c,_=self.overloaded()
            with self.assertRaisesRegex(SessionLost,reason):
                c.step(marker,now)
            self.assertEqual(c.state,"closed")

    def test_sequence_loss_is_not_overload(self):
        c=LocalDrain(0)
        c.step(Tick(0,0,0),0)
        with self.assertRaisesRegex(SessionLost,"sequence"):
            c.step(Tick(2,200,200),200)
        self.assertEqual(c.state,"closed")
