"""Offline boundary tests. No grants, saved video or training."""
import unittest
from unittest.mock import patch
import numpy as np
from . import learn
from .labels import validate,parse,evaluate_review
from .authority import banned,setup,identifier
from release.intake.gate import Blocked
setup()
from arms34.track import measure,anonymous
def fixture():
    v=dict(sha256='c'*64,bytes=123,width=320,height=200,fps_num=30,fps_den=1,frames=10,timing_verified=True)
    m=[dict(frame=i,visibility='clear',box=[12+i*6,20,42+i*6,41],event='pickup' if i==0 else 'basket' if i==9 else 'none') for i in range(10)]
    return dict(schema='aislewatch.mark34.v1',video=v,tracks=[dict(id='a',reviewed=True,marks=m)],training_consent=False)
class Checks(unittest.TestCase):
    def test_roles(self):
        d=fixture()
        validate(d,'c'*64,'val')
        for role in ('train','test','sealed','calibration','shadow'):
            with self.assertRaises(Blocked):validate(d,'c'*64,role)
        d['training_consent']=True
        validate(d,'c'*64,'train')
        with self.assertRaises(Blocked):validate(d,'c'*64,'val')
        d['training_consent']=1
        with self.assertRaises(Blocked):validate(d,'c'*64,'train')
    def test_labels(self):
        for issue in ('gap','duplicate','consent','timing','sha','repeated','bounds'):
            d=fixture();tr=d['tracks'][0];m=tr['marks']
            if issue=='gap':del m[3]
            if issue=='duplicate':d['tracks'].append(dict(tr,id='q'))
            if issue=='consent':tr['reviewed']=False
            if issue=='timing':d['video']['timing_verified']=False
            if issue=='sha':d['video']['sha256']='e'*64
            if issue=='repeated':m[3]['event']='pickup'
            if issue=='bounds':m[1]['box'][2]=321
            with self.assertRaises(Blocked):validate(d,'c'*64,'val')
    def test_json(self):
        with self.assertRaises(Blocked):parse('{"x":0,"x":1}')
    def test_denied(self):
        self.assertEqual(len(banned()),52)
        s=learn.Session();s._parts={'old':1}
        with patch.object(learn,'open_snapshot',side_effect=Blocked('revoked')),patch.object(learn,'_contribution') as train:
            with self.assertRaises(Blocked):s.run('missing',fit=True)
            train.assert_not_called()
            self.assertFalse(s._parts)
    def test_changed_report(self):
        g=dict(approved_fit=True,comparison_sha256=identifier({'a':1}))
        with patch.object(learn,'open_snapshot',return_value=(g,[],123)),patch.object(learn,'evidence',return_value={'a':2}),patch.object(learn,'_contribution') as train:
            with self.assertRaisesRegex(Blocked,'comparison'):learn.Session().run('missing',fit=True)
            train.assert_not_called()
    def test_features(self):
        f=learn.describe(np.zeros((200,320,3),np.uint8),(0,0,8,8))
        self.assertEqual(f.shape,(learn.SIZE,))
        self.assertTrue(np.isfinite(f).all())
    def test_hidden(self):
        d=fixture()
        d['tracks'][0]['marks'][4].update(visibility='hidden',box=None)
        d['tracks'].append(dict(id='other',reviewed=True,marks=[dict(frame=i,visibility='clear',box=[200,80,213,96],event='none') for i in range(10)]))
        validate(d,'c'*64,'val')
        out=evaluate_review(d,(np.zeros((200,320,3),np.uint8) for _ in range(10)))
        self.assertEqual([out[a]['supplied'] for a in 'ABC'],[0,1,19])
        self.assertFalse(out['C']['paths']['a']['continuous'])
        self.assertEqual(out['C']['paths']['a']['unknown'],[4])
    def test_unique(self):
        b=(1,2,10,15);c=(20,18,33,30)
        self.assertEqual(anonymous([c,b],[b]),anonymous([b,c],[b]))
        e={k:{t:(b,t==0,'clear') for t in (0,1)} for k in ('x','y')}
        res=measure(e,{0:{7:b},1:{7:b}},{7})
        self.assertEqual(sum(v['continuous'] for v in res['paths'].values()),1)
