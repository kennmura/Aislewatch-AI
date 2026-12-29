from dataclasses import replace
from unittest import TestCase
from path29gate.test_gate import fixture,cases
from path29gate.gate import assess
from .check import Witness,Frame,review,conflicts

def move(row,dy):
    l,t,r,b=row
    return l,t+dy,r,b+dy
def pair(kind='shelf',same=False):
    a,cal=fixture(kind,same)
    b=[replace(x,item='itemB',box=move(x.box,.13),hands=tuple(move(h,.13) for h in x.hands)) for x in a]
    return [a,b],cal
def witness(series):
    return [Frame(r.index,r.seconds,True,tuple(Witness(x.index,x.binding,x.item,str(x.index)+'_'+x.item,x.box,1,True) for x in batch))
            for batch in zip(*series,strict=True) for r in (batch[0],)]
def call(paths,cal,obs=None):
    return review(paths,witness(paths) if obs is None else obs,cal,enabled=True)

class Tests(TestCase):
    def test_prior_duplicate(self):
        (a,b),c=pair('basket')
        b=[replace(x,item='itemB') for x in a]
        self.assertTrue(all(assess(x,c,enabled=True).eligible_for_geometry_review for x in (a,b)))
        self.assertEqual(call([a,b],c).reasons,('joint_overlap',))
    def test_clear(self):
        for kind,same in [('shelf',False),('shelf',True),('basket',False)]:
            p,c=pair(kind,same)
            r=call(p,c)
            self.assertEqual(r.reasons,())
            self.assertEqual([x.destination for k,x in r.items],['S1' if same else 'D']*2)
            self.assertTrue(all(x.state=='unresolved' for k,x in r.items))
    def test_previous(self):
        for name,p,c,eligible in cases():
            if eligible is not None:
                self.assertEqual(call([p],c).items[0][1].destination,eligible)
            elif isinstance(p,(list,tuple)) and all(hasattr(x,'index') for x in p):
                r=call([p],c)
                self.assertFalse(any(x.destination for k,x in r.items),name)
    def test_disabled(self):
        p,c=pair()
        self.assertTrue(review(p,witness(p),c).reasons)
        self.assertTrue(review(p,None,c,enabled=True).reasons)
    def test_hidden_exchange(self):
        a,b=(0.,.1,.1,.2),(.15,.1,.25,.2)
        self.assertEqual(conflicts([(a,b),(b,a)]),'joint_crossing')
    def test_held_and_repick(self):
        for mode in ('held','repick'):
            p,c=pair()
            for i in range(8 if mode=='held' else len(p[1])-1,len(p[1])):
                s=p[1][i]
                p[1][i]=replace(s,hand=True,hands=(s.box,),release_seen=False)
            r=call(p,c)
            self.assertEqual([v.destination for k,v in r.items],['D',None])
    def test_bad_count(self):
        p,c=pair()
        for spec in [dict(count=2),dict(count=0),dict(count=True),dict(verified=False),dict(binding=()),dict(token='0_item'),dict(unit='itemB')]:
            f=witness(p)
            f[5]=replace(f[5],units=(replace(f[5].units[0],**spec),f[5].units[1]))
            self.assertTrue(call(p,c,f).reasons,spec)
    def test_missing_or_split(self):
        p,c=pair()
        for change in (dict(complete=False),dict(index=9),dict(seconds=-1),dict(units=())):
            frames=witness(p)
            frames[5]=replace(frames[5],**change)
            self.assertTrue(call(p,c,frames).reasons)
        self.assertTrue(call([p[0]],c,witness(p)).reasons)
        self.assertTrue(call([p[0],p[0]],c).reasons)
    def test_crossing_no_item_ownership(self):
        p,c=pair()
        p[1][7]=replace(p[1][7],box=p[0][7].box)
        self.assertTrue(call(p,c).reasons)
        p[1][8]=replace(p[1][8],item='itemC')
        self.assertTrue(call(p,c).reasons)
