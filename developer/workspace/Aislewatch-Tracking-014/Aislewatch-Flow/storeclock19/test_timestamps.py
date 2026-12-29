"""Clock integrity and continuity regressions. Generated records only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import socket
import unittest
from . import audit
from .__main__ import load,ROOT,verify


def replace_field(text,n,j,value):
    lines=text.splitlines()
    fields=lines[n+10].split(",")
    fields[j]=str(value)
    lines[n+10]=",".join(fields)
    return "\n".join(lines)


def change_stamp(text,n,value):
    return replace_field(replace_field(text,n,1,value),n,2,value)


class Evidence(unittest.TestCase):
    def setUp(self):
        self.s=load(ROOT/"source.json")
        self.t=load(ROOT/"tables.json")
        self.report=load(ROOT/"report.json")
        self.raw=self.t["full"]

    def test_regenerate_pixels_pts_and_regression(self):
        with patch.object(socket,"socket",side_effect=AssertionError("unexpected connection")):
            observed=verify()
        self.assertEqual(observed,self.report)
        self.assertEqual(observed["original"]["decoded"],16)
        self.assertEqual(observed["deleted_frame"]["decoded"],15)
        self.assertEqual(observed["legacy_resampled"],16)
        self.assertEqual(observed["legacy_duplicate_slot"],8)
        self.assertEqual(observed["deleted_frame"]["pts_ms"][7:9],[1400,1800])
        self.assertEqual(observed["deleted_frame"]["warmup"],[0,1,9,10])
        self.assertEqual(observed["deleted_frame"]["unavailable"],5)
        self.assertEqual(observed["status"],"NO-GO")
        self.assertIsNone(observed["physical_capture"])
        self.assertIsNone(observed["physical_latency"])

    def test_actual_timestamp_origin_and_rate(self):
        self.assertEqual(audit.parse(self.t["shift"])[0].pts_ms,1000)
        self.assertEqual(audit.parse(self.t["drift"])[-1].pts_ms,3300)
        with self.assertRaisesRegex(ValueError,"unbound presentation origin"):
            audit.inspect(self.s,self.t["shift"])
        with self.assertRaisesRegex(ValueError,"clock guard drift"):
            audit.inspect(self.s,self.t["drift"])

    def test_absent_timestamps_and_wrong_types(self):
        for value in ("N/A","", "400.00", "False", "1e9", "-1", "null", "0xFF"):
            with self.subTest(value=value),self.assertRaises(ValueError):
                audit.inspect(self.s,replace_field(self.raw,2,2,value))

    def test_bad_stream_layout(self):
        for key,value in (("#hash: SHA256","#hash: MD5"),("160x90","160x91"),
                          ("#tb 0: 1/1000","#tb 0: 1/0"),("rawvideo","other"),
                          ("#version: 2","#version: 3"),("pts","dts")):
            with self.subTest(key=key),self.assertRaises(ValueError):
                audit.parse(self.raw.replace(key,value))
        for field,value in [(0,"1"),(1,"9"),(3,"0"),(4,"21601"),(5,"z"*64)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                audit.parse(replace_field(self.raw,2,field,value))

    def test_no_fractional_timestamp_rounding(self):
        lines=self.raw.replace("1/1000","1/90000").splitlines()
        for i in range(10,len(lines)):
            fields=lines[i].split(",")
            for n in (1,2,3):
                fields[n]=str(int(fields[n])*90)
            lines[i]=",".join(fields)
        scale="\n".join(lines)
        self.assertEqual(audit.parse(scale),audit.parse(self.raw))
        with self.assertRaisesRegex(ValueError,"timestamp precision"):
            audit.parse(change_stamp(scale,4,72001))

    def test_absolute_reset_or_single_shift(self):
        for tag in (0,100,1100):
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError,"timestamp reset"):
                audit.parse(change_stamp(self.raw,7,tag))
        with self.assertRaisesRegex(ValueError,"timeline altered"):
            audit.inspect(self.s,change_stamp(self.raw,7,1401))

    def test_missing_producer_never_falls_back_to_decode_time(self):
        for value in (None,[],self.s[:-1],self.s+self.s[:1]):
            with self.assertRaisesRegex(ValueError,"missing generator clock"):
                audit.inspect(value,self.raw)
        self.s[8].pop("generated_ns")
        with self.assertRaisesRegex(ValueError,"producer schema"):
            audit.inspect(self.s,self.raw)

    def test_generator_clock_shift(self):
        for r in self.s:
            r["generated_ns"]+=1000000000
            r["buffered_ns"]+=1000000000
        with self.assertRaisesRegex(ValueError,"missed schedule"):
            audit.inspect(self.s,self.raw)

    def test_producer_drop_duplicate_and_reordering(self):
        for key,val in (("generated_ns",True),("generated_ns",-1),("buffered_ns",0),
                        ("slot",7),("slot",8.),("sha256","0"*64)):
            source=self.s[:]
            source[8]=dict(source[8],**{key:val})
            with self.subTest(key=key),self.assertRaises(ValueError):
                audit.inspect(source,self.raw)

    def test_swapped_or_missing_decoded_image(self):
        for tag in (self.s[8]["sha256"],self.s[4]["sha256"],"0"*64):
            with self.subTest(tag=tag),self.assertRaises(ValueError):
                audit.inspect(self.s,replace_field(self.raw,7,5,tag))
        lines=self.raw.splitlines()
        truncated="\n".join(lines[:10]+lines[11:-1])
        result=audit.inspect(self.s,truncated)
        self.assertEqual(result["missing_slots"],[0,15])
        self.assertEqual(result["warmup"],[1,2])
        self.assertEqual(result["scheduled"],16)

    def test_duplicate_filler_is_not_a_new_observation(self):
        substituted=replace_field(self.raw,8,5,self.s[7]["sha256"])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            audit.inspect(self.s,substituted)

    def test_overstated_coverage_rejected(self):
        for field,val in (("decoded",16),("missing_slots",[]),("continuous_samples",list(range(16))),
                          ("scheduled",15),("unavailable",False),("physical_availability",1.0)):
            bad=dict(self.report,deleted_frame=dict(self.report["deleted_frame"],**{field:val}))
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,"coverage mismatch"):
                audit.verify(self.s,self.t,bad)
        with self.assertRaisesRegex(ValueError,"coverage mismatch"):
            audit.verify(self.s,self.t,dict(self.report,status="GREEN"))

    def test_no_embedded_header_or_unbounded_table(self):
        for text in ("",self.raw+"#tb 0: 1/1",self.raw*200, self.raw+"\x00"):
            with self.assertRaises(ValueError):
                audit.parse(text)

    def test_duplicate_receipt_key(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)/"broken.json"
            p.write_text('{"missing": 3, "missing": 0}',encoding="ascii")
            with self.assertRaisesRegex(ValueError,"duplicate key"):
                load(p)
