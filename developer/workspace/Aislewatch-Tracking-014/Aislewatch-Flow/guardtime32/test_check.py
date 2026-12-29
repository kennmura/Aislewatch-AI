from unittest import TestCase
from guard32.fixtures import copies
from guard32.check import CheckedRestore,RestoreMismatch
from storebox29.probe import counts
from .check import GuardedTimes,validate
VALUES=['','2026-02-30T10:12:12.000Z','unknown','9999-01-01T00:00:00.000Z']
def corrupt(s,v):
    with s.open(True) as db:db.execute('UPDATE events SET created_at=?',(v,))
class Times(TestCase):
    def test_historic(self):
        results=[]
        for value in VALUES:
            with copies(candidate=CheckedRestore) as (old,guard):
                corrupt(old,value)
                guard.purge()
                results.append(counts(old))
        self.assertEqual(results,[[0,0],[0,0],[1,0],[1,0]])
    def test_quarantine_before_delete(self):
        for value in VALUES:
            with copies(candidate=GuardedTimes) as (old,guard):
                corrupt(old,value)
                with self.assertRaises(RestoreMismatch):guard.purge()
                self.assertEqual(counts(old),[1,0])
    def test_transaction(self):
        with copies(candidate=GuardedTimes) as (old,guard):
            with self.assertRaises(RestoreMismatch):corrupt(guard,'unknown')
            self.assertEqual(counts(guard),[1,0])
    def test_exact_cutoff(self):
        now='2024-02-29T12:34:56.789Z'
        validate([(now,),('2024-02-28T00:00:00.000Z',)],now)
        for v in [now+' ',now.replace('T',' '),now.replace('789','790'),now[:-1],now.replace('789Z','789+00:00'),None,'2023-02-29T00:00:00.000Z','2022-12-31T23:59:60.000Z']:
            with self.assertRaises(RestoreMismatch):validate([(v,)],now)
    def test_intact(self):
        for x in [.5,20]:
            with copies(candidate=GuardedTimes,age=x) as (old,guard):
                guard.purge()
                self.assertEqual(counts(old),[int(x<14),0])
