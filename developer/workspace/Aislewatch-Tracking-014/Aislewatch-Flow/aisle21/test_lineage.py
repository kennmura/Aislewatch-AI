from unittest import TestCase
from .lineage import audit,parse,ticks


class NativeTiming(TestCase):
    def setUp(self):
        self.times=[i*1001 for i in range(300)]
        self.rows=[[t,1001] for t in self.times]

    def test_good_rational_clock(self):
        a=audit(self.rows,self.rows,self.times,self.times,30,10)
        self.assertIsNone(a["unavailable"])
        self.assertEqual(a["end_s"],"1001/100")

    def test_sample_loss_only(self):
        a=audit(self.rows,self.rows,self.times,self.times[1:],30,10)
        self.assertEqual((a["missing"],a["skipped"],a["unavailable"]),([],[0],"SAMPLER_LOSS"))

    def test_distinct_gaps(self):
        self.rows[73][1]=2002
        del self.rows[74]
        del self.times[74]
        sampled=self.times[:1]+self.times[2:]
        a=audit(self.rows,self.rows,self.times,sampled,30,10)
        self.assertEqual((a["missing"],a["skipped"],a["changed_duration"]),([74],[1],[[73,2002]]))
        self.assertEqual(a["unavailable"],"MISSING_NATIVE")

    def test_boundary(self):
        self.rows[-1][1]=1000
        a=audit(self.rows,self.rows,self.times,self.times,30,10)
        self.assertEqual(a["unavailable"],"NONSTANDARD_PACKET_DURATION")

    def test_fail_closed(self):
        for other in (self.times[:-1],self.times+[300*1001],[],self.times[::-1]):
            with self.assertRaises(ValueError):
                audit(self.rows,self.rows,other,self.times,30,10)
        with self.assertRaises(ValueError):
            audit(self.rows,self.rows[:-1],self.times,self.times,30,10)
        for bad in ([1001,0],[0,0],[1],[301*1001],[True]):
            with self.assertRaises(ValueError):
                audit(self.rows,self.rows,self.times,bad,30,10)
        self.rows[4][1]=999
        with self.assertRaises(ValueError):
            audit(self.rows,self.rows,self.times,self.times,30,10)
        for bad in (float("nan"),float("inf"),.00001):
            with self.assertRaises(ValueError):
                ticks(bad,30)

    def test_bad_header_and_decode_count(self):
        text="#tb 0: 1/30000\n#hash: SHA256\n#codec_id 0: rawvideo\n#dimensions 0: 480x320\n"
        row="0,0,0,1001,230400,"+"3"*64
        self.assertEqual(parse(text+row,30,False),[[0,1001]])
        for bad in (text, text+row+"\n"+row, text+row.replace("230400","230399"),
                    text+row[:-1],text+row.replace("0,0,0","0,1,0"),text.replace("30000","29999")+row):
            with self.assertRaises(ValueError):
                parse(bad,30,False)
