"""Check persisted timing against fixture expectations, independent of file/stream agreement."""
import unittest
from .replay import load,OUTPUT

class Movements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result=load(OUTPUT)
        assert result["generated"] and not result["qualification"] and not result["hardware"]
        cls.rows={k:v["result"] for k,v in result["records"].items()}

    def test_complete(self):
        self.assertEqual(17,len(self.rows))
        self.assertEqual(1260,sum(r["frames"] for r in self.rows.values()))
        self.assertEqual(44,sum(len(r["notes"]) for r in self.rows.values()))
        self.assertEqual(40,sum(len(r["clips"]) for r in self.rows.values()))
        for name,r in self.rows.items():
            self.assertFalse(r["verified"] or r["decisions"] or r["alerts"])
            index=0
            for first,n,count in r["clips"]:
                self.assertGreater(count,0)
                self.assertLessEqual(first+n,r["frames"])
                for _,_,_,tick in r["notes"][index:index+count]:
                    self.assertIn(tick,range(first,first+n),name)
                index+=count
            self.assertEqual(index,len(r["notes"]))

    def test_simultaneous(self):
        for name in ["together","long"]:
            r=self.rows["original/"+name]
            self.assertEqual([2,2,1,1],[x[2] for x in r["clips"]])
            self.assertEqual(r["notes"],[[1,"shelf_exit",1,9],[2,"shelf_exit",1,9],
                [1,"shelf_seen",2,14],[2,"basket_seen",3,14],[2,"basket_exit",3,21],[2,"shelf_seen",2,25]])

    def test_no_late_relink(self):
        for group in ["original","resumed"]:
            for name in ["jump","duplicate","other","lost"]:
                self.assertEqual(self.rows[group+"/"+name]["notes"],[[1,"shelf_exit",1,9],[1,"gap",0,12]])
            self.assertEqual(self.rows[group+"/ordinary"]["notes"],
                [[1,"shelf_exit",1,9],[1,"shelf_seen",2,14 if group=="original" else 19]])

    def test_new_pick_and_basket(self):
        pickup=[[1,"shelf_exit",1,9]]
        self.assertEqual(self.rows["original/repick"]["notes"],pickup+[
            [1,"shelf_seen",2,14],[2,"shelf_exit",2,21],[2,"shelf_seen",1,26]])
        leaving=pickup+[[1,"basket_seen",3,14],[1,"basket_exit",3,21]]
        self.assertEqual(self.rows["original/basket_out"]["notes"],leaving)
        self.assertEqual(self.rows["original/basket_return"]["notes"],leaving+[[1,"shelf_seen",2,25]])
        self.assertEqual(self.rows["original/pass"]["notes"],pickup)
        self.assertEqual(self.rows["original/still"]["notes"],[])
