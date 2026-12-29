import csv
from datetime import date,timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import pilot_data as p


class TestPartition(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.media = self.root/'media'
        self.media.mkdir()
        self.rows = []
        for i, part in enumerate(p.PARTS):
            name = 'source'+str(i)+'.mp4'
            path = self.media/name
            path.write_bytes(bytes([i]))
            self.rows.append(dict(video_id="v"+str(i),relative_path=name,sha256=p.digest(path),
                                  permission_ref="r",origin="real",split=part,
                                  **{k:k+str(i) for k in p.GROUP}))
        record = self.root/'consent.txt'
        record.write_text("synthetic check only")
        self.approval = dict(approved=True, reviewer="reviewer", receipt=record.name,
                             receipt_sha256=p.digest(record),reviewed_on=date.today().isoformat(),
                             valid_through=(date.today()+timedelta(days=1)).isoformat(),
                             processing=True,commercial_training=True,commercial_evaluation=True,
                             silent_pilot=True,hashes=[r['sha256'] for r in self.rows],splits=list(p.PARTS))
        self.perms = self.root/'permissions.json'
        self.save_receipt()
        self.manifest = self.root/'videos.csv'
        with self.manifest.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=p.FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)

    def save_receipt(self):
        self.perms.write_text(json.dumps(dict(schema=1,approvals={"r":self.approval})))

    def test_family(self):
        p.validate(self.rows,[],self.media)
        for k in (*p.GROUP,"take_group","derivative_group"):
            copies=[dict(r) for r in self.rows]
            copies[0][k]=copies[3][k]="shared"
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,"crosses"):
                p.validate(copies,[],self.media)

    def test_derived_from_other_video(self):
        self.rows[1]["parent_id"] = self.rows[0]["video_id"].upper()
        with self.assertRaisesRegex(ValueError,"crosses"):
            p.validate(self.rows,[],self.media)

    def test_reject_known_and_fake_test(self):
        h=self.rows[3]["sha256"]
        for old in [dict(source_sha256=h,file_sha256="x"),dict(file_sha256=h,source_sha256="x")]:
            with self.assertRaisesRegex(ValueError,"seen"):
                p.validate(self.rows,[old],self.media)
        for origin in ["synthetic","staged"]:
            self.rows[3]["origin"]=origin
            with self.assertRaisesRegex(ValueError,"real"):
                p.validate(self.rows,[],self.media)

    def test_bad_media(self):
        for bad in ("../x","C:relative","//share/path",r"\root","x:y"):
            with self.assertRaises(ValueError):
                p.local(self.media,bad)
        self.rows[3]["sha256"]=self.rows[0]["sha256"]
        with self.assertRaisesRegex(ValueError,"repeated"):
            p.validate(self.rows,[],self.media)

    def test_guard_permissions(self):
        p.authorize(self.rows,self.perms)
        for key in ("approved","processing","commercial_training","commercial_evaluation","silent_pilot"):
            self.approval[key]=False
            self.save_receipt()
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.authorize(self.rows,self.perms)
            self.approval[key]=True
        self.save_receipt()
        (self.root/"consent.txt").write_text("modified")
        with self.assertRaisesRegex(ValueError,"changed"):
            p.authorize(self.rows,self.perms)

    def test_empty_labels(self):
        with self.assertRaises(ValueError):
            p.validate([],[],self.media)
        for k in p.FIELDS:
            with self.subTest(k=k),self.assertRaises(ValueError):
                p.validate([{**self.rows[0],k:"unknown"}],[],self.media)

    def test_groups(self):
        groups=p.validate(self.rows,[],self.media)
        weights={r["video_id"]:10. for r in self.rows}
        plan=p.grouped_plan(self.rows,groups,weights)
        self.assertEqual(set(plan["dev_only"]),{"v0","v1","v2"})
        self.assertEqual(set(plan["dev_only"].values()),set(p.DEV))
        groups.link("v1","v0")
        groups.link("v1","v2")
        self.assertIn(["v0","v1","v2"],groups.groups())
        with self.assertRaisesRegex(ValueError,"three"):
            p.grouped_plan(self.rows,groups,weights)

    def test_isolated_export(self):
        import numpy as np
        with patch.object(p,"inventory",return_value=[]),patch.object(p,"sample",return_value=np.ones((1,4))), \
                patch.object(p,"compare",return_value=None):
            dest=self.root/"dev"
            report=p.audit(self.manifest,self.media,self.perms,self.manifest,export=dest)
            self.assertFalse(report["release_eligible"])
            self.assertEqual({x["split"] for x in p.table(dest/"dev.csv")},set(p.DEV))
            self.assertEqual(len(list(dest.glob("*.mp4"))),3)
            self.assertFalse((dest/(self.rows[3]["sha256"]+".mp4")).exists())
            self.assertNotIn(str(self.root),json.dumps(report))

    def test_incomplete_history(self):
        import numpy as np
        old=[dict(file_sha256="x",source_sha256="x")]
        with patch.object(p,"inventory",return_value=old),patch.object(p,"sample",return_value=np.ones((1,4))), \
                patch.object(p,"compare",return_value=None):
            report=p.audit(self.manifest,self.media,self.perms,self.manifest)
            self.assertEqual(report["prior_visual_missing"],1)
            self.assertEqual(report["status"],"INCOMPLETE")
            with self.assertRaisesRegex(ValueError,"Export blocked"):
                p.audit(self.manifest,self.media,self.perms,self.manifest,export=self.root/"dev")

    def test_quarantine(self):
        import numpy as np
        with patch.object(p,"inventory",return_value=[]),patch.object(p,"sample",return_value=np.ones((1,4))), \
                patch.object(p,"compare",return_value={"hits":6}):
            report=p.audit(self.manifest,self.media,self.perms,self.manifest)
            self.assertEqual(report["status"],"QUARANTINE")
            self.assertEqual(len(report["quarantine"]),len(self.rows))

    def test_crop_mirror_speed_excerpt(self):
        import numpy as np
        import cv2
        rng=np.random.default_rng(57)
        frames=rng.integers(0,256,size=(25,96,128),dtype=np.uint8)
        original=p.signatures(frames)
        for altered in (frames[2:10],frames[::2],frames[3:13,12:84,16:112],
                        frames[2:20:2,12:84,16:112][:,:,::-1],
                        [cv2.GaussianBlur(x,(3,3),.85) for x in frames]):
            other=p.signatures(altered)
            self.assertTrue(p.compare(original,other))
            self.assertTrue(p.compare(other,original))
        self.assertIsNone(p.compare(original,p.signatures(rng.integers(0,256,size=(12,96,128),dtype=np.uint8))))
        with self.assertRaises(ValueError):
            p.signatures(np.zeros((5,96,128),dtype=np.uint8))


if __name__=='__main__':
    unittest.main()
