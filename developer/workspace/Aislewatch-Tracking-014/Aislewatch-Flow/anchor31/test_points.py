"""Independent generated schedules and encoded evidence checks, never a real source."""
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from edge import markers as m,vision as v
from route31 import clips,batch,replay
from . import fixtures,points


def report():
    path=Path(__file__).resolve().parents[5]/"release/runs/route31/observations.json"
    data=path.read_bytes()
    if sha256(data).hexdigest().upper()!="BF5206FBD7735FB57C500B5084CA2A80555B34E61C12CB284070718DDAB4D178":
        raise ValueError("Changed generated comparison")
    return {name:record["result"]["notes"] for name,record in json.loads(data)["records"].items()}


def oracle(case):
    group,name=case.split("/")
    frames=list(clips.schedule(name))
    if group=="resumed":
        # The five inserted frames are defined in route31.interrupt.create.
        frames=(frames[:13]+[[(frames[0][0][0],(.54,.26))]]*5+frames[13:])[:60]
    return frames


def distance(p,q):
    return hypot((p[0]-q[0])*v.W,(p[1]-q[1])*v.H)


def xy(item):
    return item["x"],item["y"]


class PositionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        clips.cv.setNumThreads(1)
        cls.reports=report()
        cls.notes=cls.reports["original/together"]
        folder=TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.home=Path(folder.name)
        cls.source=clips.create(cls.home,"together")

    def test_generated_set(self):
        found=set()
        hashes=set()
        errors=[]
        late=[]
        gaps=0
        for name,path in fixtures.sources():
            with self.subTest(case=name):
                found.add(name)
                hashes.add(sha256(path.read_bytes()).hexdigest())
                notes=self.reports[name]
                anchors=points.locate(path,notes)
                self.assertEqual(set(anchors),{tuple(row) for row in notes if row[1]!="gap"})
                if not notes:
                    self.assertEqual(points._observe(v._frames(str(path),False,Event())),([],{},60))
                expected=oracle(name)
                for row in notes:
                    episode,action,zone,tick=row
                    if action=="gap":
                        gaps+=1
                        self.assertNotIn(tuple(row),anchors)
                        continue
                    item=anchors[tuple(row)]
                    self.assertEqual(set(item),{"x","y"})
                    self.assertTrue(all(type(n) is float and 0<n<1 for n in xy(item)))
                    # Two distinct generated trajectories only in together and long.
                    # Re-pick is a second episode on the original trajectory.
                    lane=episode-1 if name in ("original/together","original/long") else 0
                    expected_center=expected[tick][lane][1]
                    error=distance(xy(item),expected_center)
                    errors.append(error)
                    self.assertLessEqual(error,2)
                    late.append(distance(expected[tick+m.DWELL-1][lane][1],expected_center))
        self.assertEqual(found,set(self.reports))
        self.assertEqual(hashes,points._GENERATED)
        self.assertEqual((len(found),gaps),(17,8))
        print("Sources %d. Visible anchors %d. Gaps withheld %d. Maximum center error %.3f px."%
              (len(found),len(errors),gaps,max(errors)),flush=True)
        print("Scheduled decision-time centers >2 px from the cue: %d of %d. Maximum %.3f px."%
              (sum(err>2 for err in late),len(late),max(late)),flush=True)

    def test_shared_cues_different_positions_and_order_invariance(self):
        original=points.locate(self.source,self.notes)
        self.assertEqual(len(original),6)
        first,second,third,fourth,*_=[xy(original[tuple(row)]) for row in self.notes]
        self.assertGreater(second[1]-first[1],.20)
        self.assertGreater(third[0]-fourth[0],.30)
        self.assertGreater(fourth[1]-third[1],.45)
        detect=m.Markers.positions
        with patch.object(m.Markers,"positions",lambda obj,raw:detect(obj,raw)[::-1]):
            self.assertEqual(points.locate(self.source,self.notes),original)

    def test_duplicate_nearby_candidate_withholds_conflicting_cue_only(self):
        detect=m.Markers.positions
        counter=0
        def nearby(detector,raw):
            nonlocal counter
            sample=detect(detector,raw)
            if counter==9:
                _,x,y=min(sample,key=lambda v:v[2])
                sample.append((99,x+.02,y))
            counter+=1
            return sample
        with patch.object(m.Markers,"positions",nearby):
            anchors=points.locate(self.source,self.notes)
        self.assertEqual(set(anchors),{tuple(row) for row in self.notes[1:]})

    def test_invalid_centers_never_get_an_indicator(self):
        for sample in ([],[(1,.50,.5),(1,.6,.5)],[(2,.5,.5)],
                       [(1,0,.2)],[(1,float("nan"),.3)],[(1,.3,1.1)]):
            self.assertIsNone(points._center(1,sample))

    def test_wrong_ledger_and_stale_source(self):
        other=[list(row) for row in self.notes]
        other[-1][-1]+=1
        for altered in (self.notes[:3],list(reversed(self.notes)),other,
                        self.reports["original/ordinary"],self.notes+self.notes):
            self.assertEqual(points.locate(self.source,altered),{})
        for malformed in (None,[],[None],["bad"],[[True,"shelf_exit",1,9]],
                          [[1,"bad action",1,9]],[[1,"shelf_exit",0,9]],[[1,"gap",1,9]]):
            self.assertEqual(points.locate(self.source,malformed),{})

    def test_incomplete_decode_after_last_cue_still_withholds_positions(self):
        frames=clips.decode(self.source)
        with patch.object(v,"_frames",return_value=iter(frames[:-1])):
            self.assertEqual(points.locate(self.source,self.notes),{})

    def test_unknown_source_bytes_stop_before_decoder(self):
        with TemporaryDirectory() as temp:
            other=Path(temp)/"generated.mp4"
            other.write_bytes(self.source.read_bytes()[:-1])
            with patch.object(v,"_frames",side_effect=AssertionError("unexpected decode")):
                self.assertEqual(points.locate(other,self.notes),{})
                self.assertEqual(points.locate(other.with_name("missing.mp4"),self.notes),{})

    def test_real_reencoded_shared_clips_at_exact_relative_offsets(self):
        # Exercise the same local evidence writer as the private desk. Measure
        # the visible center after the second encoding, using the schedule only
        # here as an independent expected trajectory and marker lookup.
        with TemporaryDirectory() as temp:
            book=replay.Notebook()
            try:
                v.run(str(self.source),False,clips.AREAS,50,Path(temp)/"evidence",Event(),
                      lambda frame:None,book.submit,lambda status:None,cue_detector=batch.Reader(clips.AREAS))
                actual=book.report()
                self.assertEqual(actual["notes"],self.notes)
                anchors=points.locate(self.source,actual["notes"])
                schedule=oracle("original/together")
                reader=m.Markers("tag_route",clips.AREAS)
                errors=[]
                self.assertEqual(len(actual["clips"]),4)
                for slot,(start,count,_) in enumerate(actual["clips"],1):
                    path=book.saved[slot][0]
                    frames=list(v._frames(str(path),False,Event()))
                    self.assertEqual(len(frames),count)
                    query="SELECT episode,action,zone,tick FROM notes WHERE clip=? ORDER BY seq"
                    for note in book.db.execute(query,(slot,)):
                        episode,_,_,tick=note
                        tag=schedule[tick][episode-1][0]
                        sample=reader.positions(frames[tick-start])
                        center,=[(x,y) for code,x,y in sample if code==tag]
                        errors.append(distance(xy(anchors[note]),center))
                reader.finish()
                self.assertEqual(len(errors),6)
                self.assertLessEqual(max(errors),2)
                print("Four written MP4s, six relative offsets. Maximum distance from decoded marker %.3f px."%
                      max(errors),flush=True)
            finally:
                book.db.close()
