import unittest


def row(key,t,x):
    return dict(item_id=key,proposal=t,points=[[n/10,x,.3,x+.1,.4,1.] for n in range(50)])


class Assignment(unittest.TestCase):
    def test_symmetric_and_preserves_entire_track(self):
        from .consensus import select
        a = [row("X",1,.2),row("Y",1,.21),row("Z",1,.22),row("bad",1,.8)]
        b = [row("B",2,.6),row("C",2,.61),row("D",2,.62),row("wrong",2,.2)]
        self.assertEqual(select(a,b),[a[1],b[1]])
        self.assertEqual(select(b[::-1],a[::-1]),[b[1],a[1]])
        self.assertEqual(select([a[0]]*4,[b[0]]*4),[])
