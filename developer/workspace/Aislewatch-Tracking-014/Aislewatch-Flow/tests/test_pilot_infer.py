"""Isolated replay and join tests. Only the bundled synthetic shelf clip is used."""
from pathlib import Path
import shutil
import tempfile
import unittest
from tools import pilot_infer as api,pilot_seal as seal,pilot_score as score


class ReplayTests(unittest.TestCase):
    def test_replay_and_join(self):
        root=seal.APP
        archive=next((d/"reference"/"Aislewatch-Tracking-014.zip" for d in (root,*list(root.parents)[:3])
                      if (d/"reference"/"Aislewatch-Tracking-014.zip").is_file()),None)
        if not archive:
            self.skipTest("Reference 0.14 ZIP not included in this checkout")
        with tempfile.TemporaryDirectory(dir=root) as td:
            base=Path(td)
            assets={}
            for name,source in (("baseline",archive),("weights",api.pilot_features.MODEL),
                                ("inference_adapter",Path(api.__file__))):
                shutil.copyfile(source,base/name)
                assets[name]=seal.digest(base/name)
            for name,data in (("settings",dict(rate=12,width=640,pose=False,learned=False,aggregate=True)),
                              ("hardware",api.hardware()),("thresholds",dict(minimum=.35)),
                              ("zones",{"v":dict(shelves={"A":[.05,.05,.7,.6]},boundary=[.85,.1,.1,.7])})):
                seal._publish(base/name,data)
                assets[name]=seal.digest(base/name)
            shutil.copyfile(root/"samples"/"shelf-test.mp4",base/"v.mp4")
            req=dict(job="fixture",operator="fixture",mode="single",partition="test",protocol="natural",
                     code_sha256=seal.code_hash(),assets=assets,inputs={"v":seal.digest(base/"v.mp4")})
            seal._publish(base/"req",req)
            seal._publish(base/"sources",dict(sources={"v":"v.mp4"},assets={n:n for n in assets}))
            h=api.run(base/"req",base/"sources",base/"raw")
            seal._publish(base/"index",dict(job="fixture",encounters=[
                dict(trial_id="one",video_id="v",start_s=0,end_s=8)]))
            api.join(base/"raw",base/"index",base/"paired",h)
            r=seal.read(base/"paired")
            self.assertEqual(r["baseline"]["predictions"][0]["trial_id"],"one")
            self.assertEqual(r["candidate"]["predictions"][0]["status"],"ok")
            with self.assertRaises(ValueError):
                api.join(base/"raw",base/"index",base/"second","bad")
            (base/"settings").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                api.run(base/"req",base/"sources",base/"bad")

    def test_unassigned_alerts_and_points(self):
        items=[dict(item_id="a",kind=k,seconds=t,destination=d) for k,t,d in
               [("pickup",1,None),("review",2,None),("shelf",3,"B"),("review",4,None)]]
        track=dict(track_id="a",source_zone="A",points=[[t,.1,.2,.1,.1] for t in (1,2,3)],gaps=[],conflict=False)
        rec=dict(candidate=dict(events=items,tracks=[track]),blocks=[dict(end_s=5,review=True)])
        rows,baseline,extra=api._join_video("v",rec,[dict(trial_id="1",video_id="v",start_s=0,end_s=3.5)])
        self.assertEqual(rows[0]["tracks"][0]["destination"],"other_shelf")
        self.assertEqual(len(rows[0]["alerts"]),1)
        self.assertEqual(len(extra),1)
        t=dict(trial_id="1",mode="single",protocol="natural",event_group="1",store_id="S",session_id="s",
               start_s=0,end_s=3.5,items=[],pickup_truth="no",exception_truth="no")
        exposure=[dict(store_id="S",camera_id="v",staffed_day="d",start_s=0,end_s=5,usable_s=5,outside_alerts=extra)]
        for exp in (None,exposure):
            r=score.evaluate([t],rows,outside_alerts=extra,exposure=exp)
            self.assertEqual(r["workload"]["irrelevant"],2)
