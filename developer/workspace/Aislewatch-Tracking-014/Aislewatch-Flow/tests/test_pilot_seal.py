"""Isolated contract fixtures. No footage, real permissions, or live registry."""
from pathlib import Path
import csv
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tools import pilot_seal as seal


class CustodyTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(folder.cleanup)
        self.tmp=Path(folder.name)
        self.root=self.tmp/"job"
        self.root.mkdir()
        self.plan=self.root/"plan.json"
        self.request=self.tmp/"request.json"
        self.labels=self.tmp/"truth.json"
        self.preds=self.tmp/"paired.json"
        self.report=self.tmp/"report.json"
        self.media=self.root/"media"
        self.media.mkdir()
        for obj,name,value in ((seal,"REGISTRY",self.tmp/"registry"/"record.sqlite"),
                               (seal,"BASELINE",seal.sha(b"baseline")),
                               (seal,"code_hash",lambda:"d"*64),
                               (seal.data,"inventory",lambda path:[])):
            m=patch.object(obj,name,value)
            m.start()
            self.addCleanup(m.stop)
        self.entries={}
        for k in seal.FILES:
            self.asset(k,k.encode())
        self.plan_fields=dict(schema=1,cohort="test-A",partition="test",mode="single",protocol="natural",
                              version="v1",operator="infer",reviewer="review",custodian="keeper",
                              media="media",code_sha256=seal.code_hash())
        self.rows=[]
        self.truth=[]
        self.outputs=[]
        for i,split in enumerate(["train","val","calibration","shadow"]+["test"]*20):
            v="v"+str(i)
            file=self.media/(v+".mp4")
            file.write_text(v,encoding="utf-8")
            row={k:v for k in (*seal.data.GROUP,"video_id")}
            row["store_id"]="store"+str(i%5) if split=="test" else "dev"+v
            row.update(relative_path=file.name,sha256=seal.digest(file),split=split,origin="real",permission_ref="A")
            self.rows.append(row)
            if split=="test":
                self.truth.append(dict(trial_id=v,video_ids=[v],event_group=v,session_id=v,store_id=row["store_id"],
                                       camera_id=v,start_s=0,end_s=5,version="v1",mode="single",protocol="natural",
                                       lighting="studio",crowd="low",product_size="big",occlusion="clear",
                                       active=True,annotator_a="a",annotator_b="b",agreement=True,origin="real",
                                       pickup_truth="no",exception_truth="no",items=[]))
                self.outputs.append(dict(trial_id=v,status="ok",tracks=[],alerts=[],review=False))
        self.labels.write_bytes(seal.encode(dict(trials=self.truth)))
        self.plan_fields["label_sha256"]=seal.digest(self.labels)
        with (self.root/"manifest").open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=seal.data.FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        self.asset("manifest",(self.root/"manifest").read_bytes())
        proof=self.root/"receipt"
        proof.write_bytes(b"testing")
        self.asset("permissions",dict(schema=1,approvals=dict(A=dict(reviewer="reviewer",approved=True,
                    receipt="receipt",receipt_sha256=seal.digest(proof),reviewed_on="2000-01-01",
                    valid_through="2100-01-01",hashes=[r["sha256"] for r in self.rows],
                    splits=list(seal.data.PARTS),commercial_training=True,commercial_evaluation=True,
                    processing=True,silent_pilot=True))))
        self.asset("audit",dict(schema=1,status="AWAITING_INDEPENDENT_REVIEW",missing=[],quarantine=[],
                      prior_visual_missing=0,groups=[[r["video_id"]] for r in self.rows],
                      bindings=dict(manifest=seal.digest(self.root/"manifest"),permissions=seal.digest(self.root/"permissions"),
                                    prior=seal.digest(self.root/"prior"),screen=seal.digest(seal.data.__file__))))
        self.asset("zones",{t["trial_id"]:dict(shelves=[1]) for t in self.truth})
        for name in ("thresholds","settings","hardware"):
            self.asset(name,{name:"fixture"})
        values=dict(tp=10,fn=0,fp=0,tn=10)
        self.asset("validation",dict(schema_version=1,partition="val",mode="single",pickup=values,staff=values,
                         destinations={k:dict(correct=5,total=5) for k in ("same_shelf","other_shelf","basket_cart")}))
        classes=dict(positives=[40]*5,negatives=[100]*5)
        self.asset("budget",dict(stores=5,sessions=20,pickup=classes,staff=classes,
                                 same_shelf=100,other_shelf=100,basket_cart=100))
        self.bind()

    def asset(self,k,data):
        (self.root/k).write_bytes(data if isinstance(data,bytes) else seal.encode(data))
        self.entries[k]=dict(path=k,sha256=seal.digest(self.root/k))

    def bind(self):
        fixed={k:v["sha256"] for k,v in self.entries.items() if k!="approvals"}
        fixed.update({k:v for k,v in self.plan_fields.items() if k not in ("schema","media")})
        self.asset("approvals",dict({k:True for k in seal.APPROVALS},reviewer="review",binding=seal.key(fixed)))
        self.plan.write_bytes(seal.encode(dict(self.plan_fields,artifacts=self.entries)))

    def reserve(self):
        job=seal.reserve(self.plan,self.request)
        request=seal.read(self.request)
        self.assertNotIn("label_sha256",request)
        self.assertEqual(len(request["inputs"]),20)
        self.assertNotIn("v1",request["inputs"])
        run=dict(source_hashes=request["inputs"],complete_chronological_replay=True,predictions=self.outputs)
        self.preds.write_bytes(seal.encode(dict(operator="infer",job=job,candidate=run,baseline=run)))
        return job

    def test_single_commit_paired_score_and_recovery(self):
        job=self.reserve()
        with self.assertRaises(ValueError):
            seal.score(self.plan,self.labels,self.report)
        recorded=seal.commit(self.plan,self.preds)
        with self.assertRaises(ValueError):
            seal.commit(self.plan,self.preds)
        self.preds.write_bytes(b"altered after commitment")
        seal.score(self.plan,self.labels,self.report)
        result=seal.read(self.report)
        self.assertEqual(result["paired_sha256"],recorded)
        self.assertFalse(result["release_authorized"])
        self.assertFalse(result["candidate"]["offline_numeric_pass"])
        self.assertEqual(result["compatibility"]["baseline"]["tn"],20)
        with self.assertRaises(ValueError):
            seal.score(self.plan,self.labels,self.tmp/"other")
        seal.recover(job,self.tmp/"restored")
        self.assertEqual((self.tmp/"restored").read_bytes(),self.report.read_bytes())

    def test_wrong_labels_burn_scoring_attempt(self):
        self.reserve()
        seal.commit(self.plan,self.preds)
        with self.assertRaises(ValueError):
            seal.score(self.plan,self.preds,self.report)
        with self.assertRaises(ValueError):
            seal.score(self.plan,self.labels,self.report)

    def test_renaming_cannot_reuse_components(self):
        self.reserve()
        self.plan_fields.update(cohort="newname",label_sha256="a"*64)
        self.bind()
        moved=self.tmp/"moved"
        shutil.copytree(self.root,moved)
        with self.assertRaisesRegex(ValueError,"consumed"):
            seal.reserve(moved/"plan.json",self.tmp/"again")

    def test_missing_baseline_burns_commit(self):
        self.reserve()
        payload=seal.read(self.preds)
        payload["baseline"]["predictions"].pop()
        broken=self.tmp/"broken"
        broken.write_bytes(seal.encode(payload))
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            seal.commit(self.plan,broken)
        with self.assertRaises(ValueError):
            seal.commit(self.plan,self.preds)

    def test_no_changed_assets_or_receipts(self):
        for name in ("settings","weights","hardware","thresholds","zones","inference_adapter","receipt","media/v5.mp4"):
            with self.subTest(name=name):
                f=self.root/name
                data=f.read_bytes()
                f.write_bytes(b"oops")
                with self.assertRaises(ValueError):
                    seal.reserve(self.plan,self.request)
                f.write_bytes(data)
        self.assertFalse(seal.REGISTRY.exists())

    def test_gaps_block_before_consumption(self):
        budget=seal.read(self.root/"budget")
        self.asset("budget",dict(budget,stores=3))
        self.bind()
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            seal.reserve(self.plan,self.request)
        self.asset("budget",budget)
        self.plan_fields["reviewer"]="infer"
        self.bind()
        with self.assertRaisesRegex(ValueError,"roles"):
            seal.reserve(self.plan,self.request)
        self.assertFalse(seal.REGISTRY.exists())

    def test_development_failure_blocks(self):
        val=seal.read(self.root/"validation")
        val["staff"]["fp"]=2
        self.asset("validation",val)
        self.bind()
        with self.assertRaisesRegex(ValueError,"Development"):
            seal.reserve(self.plan,self.request)
