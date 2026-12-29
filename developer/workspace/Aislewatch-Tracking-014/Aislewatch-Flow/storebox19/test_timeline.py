import unittest
from .timeline import Timeline,Tick,SessionLost


def tick(n):
    return Tick(n,10000+200*n,200*n)


class Faults(unittest.TestCase):
    def healthy(self):
        channel = Timeline()
        epoch = channel.begin(0)
        for n in range(2):
            self.assertIsNone(channel.ingest(epoch,tick(n),200*n))
        active = channel.ingest(epoch,tick(2),400)
        self.assertIsNotNone(active)
        channel.cache(active,400,b"\xff\xd8test")
        return channel,epoch,active

    def test_invalid_inputs_revoke_and_require_new_decoder(self):
        for reason,t,now in [
            ("sequence",Tick(4,10600,600),600),
            ("sequence",Tick(2,10600,600),600),
            ("presentation",Tick(3,10000,600),600),
            ("presentation",Tick(3,11500,600),600),
            ("capture_gap",Tick(3,10600,900),900),
            ("capture_gap",Tick(3,10600,400),600),
            ("clock_origin",Tick(3,10600,601),600),
            ("host_clock",tick(3),399),
            ("backlog",tick(3),1601),
            ("metadata",None,600),
            ("metadata",Tick(True,10600,600),600),
            ("metadata",Tick(3,None,600),600),
            ("metadata",Tick(3,10600,float("nan")),600),
        ]:
            with self.subTest(reason=reason):
                c,g,old = self.healthy()
                with self.assertRaisesRegex(SessionLost,reason):
                    c.ingest(g,t,now)
                self.assertIsNone(c.preview(2000))
                with self.assertRaisesRegex(SessionLost,"revoked"):
                    c.ingest(g,tick(3),600)
                with self.assertRaisesRegex(SessionLost,"revoked"):
                    c.apply(old,2000,lambda:self.fail("expired event"))
                self.assertEqual(c.stats()["state"],"offline")

    def test_cumulative_drift_and_reset(self):
        c=Timeline()
        g=c.begin(0)
        for n in range(11):
            c.ingest(g,Tick(n,220*n,200*n),200*n)
        with self.assertRaisesRegex(SessionLost,"drift"):
            c.ingest(g,Tick(11,220*11,2200),2200)
        fresh=c.begin(2400)
        for n in range(3):
            r=c.ingest(fresh,Tick(n,200*n,2400+200*n),2400+200*n)
        self.assertIsNotNone(r)
        self.assertEqual(c.stats()["state"],"ready")

    def test_expire_without_reader_or_heartbeat(self):
        c,g,r=self.healthy()
        self.assertTrue(c.preview(1400))
        self.assertIsNone(c.preview(1401))
        self.assertEqual(c.stats()["state"],"offline")

    def test_reader_pause_even_when_no_preview_requested(self):
        c,g,_=self.healthy()
        # Packet is 801 ms old, but delivery stopped for over a second.
        with self.assertRaisesRegex(SessionLost,"silence"):
            c.ingest(g,tick(3),1401)

    def test_session_without_initial_frames(self):
        c=Timeline()
        g=c.begin(0)
        with self.assertRaisesRegex(SessionLost,"silence"):
            c.ingest(g,Tick(0,0,4000),4000)

    def test_expire_preview_while_data_arrives(self):
        c,g,r=self.healthy()
        for n in range(3,9):
            c.ingest(g,tick(n),200*n)
        self.assertIsNone(c.preview(1600))
        self.assertEqual(c.stats()["state"],"ready")
        self.assertEqual(c.stats()["counts"]["expired_preview"],1)

    def test_no_late_completion_after_stall(self):
        c,g,r=self.healthy()
        calls=[]
        with self.assertRaisesRegex(SessionLost,"completion_lag"):
            c.apply(r,1401,lambda:calls.append(True))
        self.assertFalse(calls)
        self.assertIsNone(c.preview(1401))

    def test_old_session_cannot_overwrite_new_one(self):
        c,g,r=self.healthy()
        new=c.begin(500)
        for n in range(3):
            token=c.ingest(new,Tick(n,200*n,500+200*n),500+200*n)
        c.cache(token,900,b"\xff\xd8current")
        for action in [lambda:c.ingest(g,tick(3),10000000),
                       lambda:c.cache(r,1,b"\xff\xd8stale"),
                       lambda:c.apply(r,0,lambda:None)]:
            with self.assertRaisesRegex(SessionLost,"revoked"):
                action()
        c.end(g)
        self.assertEqual(c.preview(910),b"\xff\xd8current")
        self.assertEqual(c.apply(token,920,lambda:17),17)

    def test_slow_consumer_and_bad_local_writer(self):
        c,g,r=self.healthy()
        with self.assertRaisesRegex(SessionLost,"local_sink"):
            c.apply(r,410,lambda:1/0)
        self.assertIsNone(c.preview(415))
        c,g,r=self.healthy()
        newer=c.ingest(g,tick(3),600)
        with self.assertRaisesRegex(SessionLost,"revoked"):
            c.apply(r,600,lambda:self.fail("stale receipt"))
        self.assertEqual(c.apply(newer,620,lambda:17),17)

    def test_isolation_and_untrusted_receipts(self):
        a,g,old=self.healthy()
        b,k,other=self.healthy()
        self.assertEqual(old,other)
        with self.assertRaisesRegex(SessionLost,"revoked"):
            b.apply(old,400,lambda:self.fail("wrong channel"))
        self.assertIsNone(a.preview(1800))
        self.assertTrue(b.preview(600))
        b.end(k)
        self.assertIsNone(b.preview(610))

    def test_oversized_and_malformed_previews(self):
        for invalid in [b"bad",b"\xff\xd8"+bytes(Timeline.MAX_PREVIEW),bytearray()]:
            c,_,r=self.healthy()
            with self.assertRaisesRegex(SessionLost,"preview"):
                c.cache(r,500,invalid)
            self.assertIsNone(c.preview(510))

    def test_source_before_session_not_rebased(self):
        c=Timeline()
        g=c.begin(800)
        with self.assertRaisesRegex(SessionLost,"clock_origin"):
            c.ingest(g,tick(0),800)
