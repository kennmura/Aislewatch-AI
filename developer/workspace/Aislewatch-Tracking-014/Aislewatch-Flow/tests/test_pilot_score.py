"""Fabricated numerical fixtures only. They supply no recognition evidence."""
import itertools
import json
import math
import random
import unittest

from tools import pilot_score as score


def make_pair(n=1, *, exception=False, dest="other_shelf"):
    name=str(n)
    item=dict(item_id="i", source_zone="shelf", video_id="cam", separation=[1,.2,.2,.1,.1],
              carry=[2,.4,.4,.1,.1], destination=dest, visible=False, exception=exception)
    if dest in score.DESTINATIONS:
        item.update(release=[3,.6,.6,.1,.1], release_zone="box", visible=True)
    if exception:
        item["exception_s"]=4
    t=dict(trial_id=name, event_group=name, mode="single", protocol="full",
           session_id="s"+name, store_id="shop"+name, start_s=0, end_s=5,
           pickup_truth="yes", exception_truth="yes" if exception else "no", items=[item])
    track=dict(track_id="t",source_zone="shelf", video_id="cam", destination=dest,
               points=[item["separation"],item["carry"]])
    if item.get("release"):
        track.update(release_zone="box",release_s=3)
        track["points"].append(item["release"])
    alerts=[dict(decision_id="d"+name, track_ids=["t"], time_s=4)] if exception else []
    return t,dict(trial_id=name,status="ok",tracks=[track],alerts=alerts)


def strict(t):
    return dict(t, origin="real", active=True, annotator_a="one", annotator_b="two",
                agreement=True, version="v", camera_id="cam", lighting="dim", crowd="low",
                product_size="small", occlusion="clear")


def quiet(t,p):
    t.update(items=[],pickup_truth="no",exception_truth="no")
    p.update(tracks=[],alerts=[])
    return t,p


def run(t,p,**kw):
    return score.evaluate([t],[p],**kw)


class TrialTests(unittest.TestCase):
    def test_point_guards(self):
        self.assertFalse(score.binary(10,0,1,19)["point_pass"])
        self.assertTrue(score.binary(10,0,1,20)["point_pass"])
        self.assertFalse(score.binary(0,0,0,500)["point_pass"])
        self.assertFalse(score.binary(0,1,0,500)["point_pass"])
        self.assertFalse(score.binary(4,2,0,500)["point_pass"])
        self.assertLess(score.wilson(16,500)[1],.05)
        self.assertGreater(score.wilson(17,500)[1],.05)
        self.assertGreater(score.wilson(0,10)[1],.05)
        self.assertIsNone(score.binary(0,0,0,0)["precision"])
        with self.assertRaises(ValueError):
            score.binary(-1,1,1,1)

    def test_soak_schedule_and_late_delivery(self):
        hours=72*3600
        row=dict(start_s=0,end_s=hours,load=2,decision_ids=["1"], usable_camera_s=2*hours*.995,
                 clips_lost=0,restarts=1,peak_memory_bytes=500)
        alert=dict(decision_id="1",event_s=1,decision_s=3,screen_s=8)
        a=score.score_soak([row],[alert],load=2)
        self.assertEqual(a["scheduled_camera_hours"],144)
        self.assertEqual(a["event_to_review_p95_s"],7)
        self.assertTrue(a["numeric_pass"])
        self.assertFalse(a["release_authorized"])
        self.assertFalse(score.score_soak([row],[dict(alert,screen_s=8.1)],load=2)["numeric_pass"])
        self.assertFalse(score.score_soak([dict(row,clips_lost=1)],[alert],load=2)["numeric_pass"])
        self.assertFalse(score.score_soak([dict(row,decision_ids=[])],[],load=2)["numeric_pass"])
        with self.assertRaises(ValueError):
            score.score_soak([row],[],load=2)
        with self.assertRaises(ValueError):
            score.score_soak([row,dict(row,start_s=hours+1,end_s=3*hours)], [alert],load=2)

    def test_spurious_closure_on_a_negative(self):
        t,p=make_pair()
        t.update(pickup_truth="no",items=[])
        r=run(t,p)
        self.assertEqual(r["closures"]["unsupported"],1)
        self.assertIsNone(r["closures"]["unsupported_per_100_placements"])
        self.assertEqual(r["pickup"]["fp"],1)
        self.assertEqual(r["staff"]["tn"],1)

    def test_assignment_agrees_with_exhaustive_oracle(self):
        rng = random.Random(12)
        for n,m in itertools.product(range(1,5),repeat=2):
            for _ in range(10):
                edges={(i,j):dict(quality=rng.random()) for i in range(n) for j in range(m)
                       if rng.random() < .65}
                def objective(a):
                    return len(a), sum(edges[k]["quality"] for k in a.items())
                got=score._assignment(edges,n,m)
                self.assertEqual(len(got),len(set(got.values())))
                matchings=({i:j for i,j in enumerate(choices) if (i,j) in edges}
                           for choices in itertools.permutations(range(m+n),n))
                expected=max(map(objective,matchings))
                self.assertEqual(expected[0],len(got))
                self.assertAlmostEqual(expected[1],objective(got)[1])

    def test_one_item_visible_release(self):
        for dest in score.DESTINATIONS:
            t,p=make_pair(dest=dest)
            r=run(t,p)
            self.assertEqual(r["pickup"]["tp"],1)
            self.assertEqual(r["staff"]["tn"],1)
            self.assertEqual(r["destinations"][dest]["correct"],1)
            self.assertFalse(r["release_authorized"])
            self.assertIsNone(r["pickup"]["conservative"]["recall_lower"])
            self.assertIsNone(r["workload"]["precision"])
            json.dumps(r,allow_nan=False)

    def test_carry_only_and_invisible_placement(self):
        for d in ("unclear","unresolved","held"):
            t,p=make_pair(dest=d)
            t["exception_truth"]="uncertain"
            p["alerts"].append(dict(decision_id="X",track_ids=["t"]))
            r=run(t,p)
            self.assertEqual(r["staff"]["uncertain"],1)
            self.assertEqual(r["staff"]["worst_case"]["fp"],1)
            self.assertEqual(r["workload"]["irrelevant"],1)
            self.assertFalse(r["items"][0]["correct"])
            self.assertEqual(r["destinations"]["same_shelf"]["total"],0)

    def test_quiet_and_unmatched(self):
        t,p=make_pair()
        p["tracks"]=[]
        r=run(t,p)
        self.assertEqual(r["pickup"]["fn"],1)
        self.assertEqual(r["destinations"]["other_shelf"]["success"],0)
        self.assertEqual(run(*quiet(t,p))["pickup"]["tn"],1)
        self.assertFalse(r["shadow_numeric_pass"])

    def test_wrong_source_camera_box_and_timing_miss(self):
        for update in (dict(source_zone="other"),dict(video_id="elsewhere"),
                       dict(separation=[1,.9,.9,.1,.1]),dict(carry=[.2,.4,.4,.1,.1],separation=[0,.2,.2,.1,.1]),
                       dict(carry=[2,.1,.1,.1,.1]),dict(pickup_s=1.999)):
            t,p=make_pair(exception=True,dest="held")
            p["tracks"][0].update(update)
            r=run(t,p)
            self.assertEqual(r["pickup"]["fn"],1,update)
            self.assertEqual(r["staff"]["fn"],1,update)
            self.assertEqual(r["workload"]["irrelevant"],1)
            self.assertEqual(r["trials"][0]["extra_tracks"],["t"])

    def test_release_error_is_not_pickup_error(self):
        for patch in (dict(release_zone="wrong"), dict(destination="same_shelf"),
                      dict(release_s=3.2),dict(release=[4.2,.6,.6,.1,.1]),
                      dict(release=[3,.05,.05,.1,.1])):
            t,p=make_pair()
            p["tracks"][0].update(patch)
            r=run(t,p)
            self.assertEqual(r["pickup"]["tp"],1)
            self.assertEqual(r["destinations"]["other_shelf"]["success"],0)

    def test_every_item_required_and_no_double_credit(self):
        t,p=make_pair(exception=True,dest="held")
        t["items"].append(dict(t["items"][0],item_id="second"))
        r=run(t,p)
        self.assertEqual(r["pickup"]["fn"],1)
        self.assertEqual(r["staff"]["fn"],1)
        self.assertEqual(sum(x["picked"] for x in r["items"]),1)
        p["tracks"].append(dict(p["tracks"][0],track_id="second"))
        self.assertEqual(run(t,p)["staff"]["fn"],1)
        p["alerts"][0]["track_ids"].append("second")
        self.assertEqual(run(t,p)["staff"]["tp"],1)

    def test_synchronized_cameras_count_once(self):
        t,p=make_pair()
        item=t["items"][0]
        item["views"]=[dict(item,video_id="a"),dict(item,video_id="b")]
        p["tracks"][0]["video_id"]="b"
        r=run(t,p)
        self.assertEqual(r["pickup"]["tp"],1)
        self.assertEqual(len(r["items"]),1)
        self.assertEqual(r["items"][0]["match"]["video_id"],"b")

    def test_alert_timing_and_duplicate_workload(self):
        t,p=make_pair(exception=True,dest="held")
        p["alerts"][0]["time_s"]=2.9
        self.assertEqual(run(t,p)["staff"]["fn"],1)
        p["alerts"].extend([dict(decision_id=i,track_ids=["t"],time_s=3.) for i in ("b","c")])
        r=run(t,p)
        self.assertEqual(r["staff"]["tp"],1)
        self.assertEqual(r["workload"]["useful"],1)
        self.assertEqual(r["workload"]["irrelevant"],2)
        self.assertAlmostEqual(r["workload"]["precision"],1/3)

    def test_shift_clock_and_outside_alerts(self):
        t,p=make_pair(exception=True,dest="held")
        a=dict(store_id="shop1", camera_id="one", staffed_day="day", start_s=0,end_s=3600,usable_s=3600)
        b=dict(a,camera_id="two",outside_alerts=[dict(decision_id="outside")])
        r=run(t,p,exposure=[a,b])
        self.assertEqual(r["workload"]["staffed_days"],1)
        self.assertEqual(r["workload"]["per_camera_hour"],.5)
        self.assertEqual(r["workload"]["false_share"],.5)
        self.assertFalse(r["shadow_numeric_pass"])
        with self.assertRaises(ValueError):
            run(t,p,exposure=[a,a])

    def test_missing_or_failing_output_invalidates(self):
        t,p=make_pair()
        for predictions in ([],[p,p],[dict(p,status="failed")],[dict(p,tracks=None)],
                            [dict(p,alerts=None)],[dict(p,trial_id="bad")]):
            with self.assertRaises(ValueError):
                score.evaluate([t],predictions)
        p["tracks"][0]["points"][0][1]=math.nan
        with self.assertRaises(ValueError):
            run(t,p)

    def test_mode_overlap_and_repeated_views(self):
        a,x=make_pair(1)
        b,y=make_pair(2)
        for patch in (dict(mode="paired"),dict(protocol="manual"),dict(event_group=a["event_group"]),
                      dict(session_id=a["session_id"]),dict(store_id=a["store_id"],session_id=a["session_id"])):
            with self.assertRaises(ValueError):
                score.evaluate([a,dict(b,**patch)],[x,y])

    def test_blind_evidence_integrity(self):
        t,p=make_pair()
        for patch in (dict(origin="synthetic"),dict(annotator_b="one"),dict(agreement=False),
                      dict(agreement=False,adjudicator="one"),dict(active=False)):
            with self.assertRaises(ValueError):
                run(dict(strict(t),**patch),p,partition="test")
        with self.assertRaises(ValueError):
            run(strict(t),p,partition="test",replicates=200)
        r=run(dict(strict(t),agreement=False,adjudicator="third"),p,partition="test")
        self.assertFalse(r["offline_numeric_pass"])
        self.assertEqual(r["deficits"]["stores"],4)

    def test_bootstrap_empty_classes_and_determinism(self):
        t,p=make_pair()
        u,q=quiet(*make_pair(2))
        a=score.evaluate([t,u],[p,q])
        b=score.evaluate([u,t],[p,q])
        self.assertEqual(a["cluster"],b["cluster"])
        self.assertEqual(a["cluster"]["replicates"],10000)
        self.assertGreater(a["cluster"]["empty_replicates"]["pickup.fpr_upper"],0)
        self.assertEqual(a["pickup"]["conservative"]["recall_lower"],0)
        self.assertEqual(a["pickup"]["conservative"]["fpr_upper"],1)
        self.assertFalse(a["gates"]["pickup.negatives.distribution"])

    def test_numeric_pass_never_grants_release(self):
        labels,predictions=[],[]
        for i in range(1600):
            band=i//200
            t,p=make_pair(i,exception=band==0,dest=("held",*score.DESTINATIONS,"held","held","held")[band])
            if band>=5:
                quiet(t,p)
            n=i%20
            offset=5*(i//20)
            t.update(store_id="s"+str(n%5), session_id="session"+str(n),start_s=offset,end_s=offset+5)
            if t["items"]:
                for point in p["tracks"][0]["points"]:
                    point[0]+=offset
                if band==0:
                    t["items"][0]["exception_s"]+=offset
                    p["alerts"][0]["time_s"]+=offset
                else:
                    p["tracks"][0]["release_s"]+=offset
            labels.append(strict(t))
            predictions.append(p)
        r=score.evaluate(labels,predictions,partition="test")
        self.assertTrue(r["offline_numeric_pass"],r["gates"])
        self.assertFalse(r["release_authorized"])
        self.assertFalse(r["shadow_numeric_pass"])
        self.assertEqual(r["groups"]["store_id"]["s2"]["pickup"]["total"],320)
