"""Short numeric regression cases. No video footage or real-world performance claims."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from fastapi import HTTPException
from edge import behavior, sequence, journey
from edge.app import validate_mode

AREA=[.48,.33,.31,.55]
def pose(wrist):
    return ((.72,.48),.22,(.72,.59),(wrist,None))


class Handling(TestCase):
    def test_setup_requires_small_zone_and_verified_assets_at_runtime(self):
        with patch('edge.behavior.available',return_value={'pose':False}):
            with self.assertRaises(HTTPException):
                validate_mode('sequence',AREA)
        with patch('edge.behavior.available',return_value={'pose':True}):
            with self.assertRaises(HTTPException):
                validate_mode('sequence',[0,0,1,1])
            validate_mode('sequence',AREA)
            with self.assertRaises(HTTPException):
                validate_mode('invalid',AREA)

    def test_sizes_and_no_pose(self):
        s=sequence.Sequence(AREA)
        self.assertTrue(all(len(s.model[k])==80 for k in ('mean','scale','weights')))
        self.assertTrue(np.all(np.array(s.model['scale'])>0))
        self.assertFalse(any(s.observe([],[],i) for i in range(50)))
        self.assertEqual(len(s.rows),35)
        self.assertIsNone(sequence.score(s.rows,s.model))
        self.assertTrue(np.isfinite(sequence.summarize(s.rows)).all())

    def test_no_shelf_or_too_few_samples(self):
        s=sequence.Sequence(AREA)
        for i in range(35):
            self.assertFalse(s.observe([pose((.69,.58))],[],i))
        self.assertIsNone(sequence.score(s.rows,s.model))
        for i in range(2):
            s.observe([pose((1.0,.53))],[],i)
        self.assertIsNone(sequence.score(list(s.rows)[-19:],s.model))
        self.assertIsNotNone(sequence.score(s.rows,s.model))

    def test_score_timing_cooldown_and_priority(self):
        class Stub:
            def observe(self,raw):
                return [pose((1.0,.53))],[]
        b=behavior.Behavior('sequence',AREA,50,Stub())
        with patch('edge.sequence.score',side_effect=lambda r,m: .60 if len(r)>=20 else None):
            events=[e for i in range(56) if (e:=b.step(None,i))]
        self.assertEqual([x["offset"] for x in events],[3.8,10.8])
        self.assertEqual(events[0]['kind'],'handling_pattern')
        self.assertIsNone(b.finish())
        self.assertEqual(journey._INITIAL[events[0]['kind']],('review','immediate',0,None))

    def test_geometry_needs_two_reaches_and_two_returns(self):
        for bags,expected in [([], 'hand_to_body'),([(.67,.47,.13,.14)],'hand_to_bag')]:
            g=behavior.Geometry('interaction',AREA)
            decisions=[g.classify([pose(w)],bags,i) for i,w in
                enumerate([(1.08,.50)]*2+[(.71,.56)]*2)]
            self.assertEqual(decisions,[None,None,None,expected])
        g=behavior.Geometry('interaction',AREA)
        self.assertFalse(any(g.classify([pose(w)],[],i) for i,w in
                enumerate([(1.08,.50)]+[(.71,.56)]*3)))

    def test_crossing_abstains_still_or_interrupted(self):
        g=behavior.Geometry('exit',[.42,.3,.25,.6])
        def person(x):
            return [((x,.46),.22,(x,.57),(None,None))]
        path=[person(.67),person(.72),[],person(.8),person(.8),person(.73),person(.71),person(.78),person(.79)]
        self.assertEqual([g.classify(p,[],i) for i,p in enumerate(path)], [None]*8+['exit_crossing'])
