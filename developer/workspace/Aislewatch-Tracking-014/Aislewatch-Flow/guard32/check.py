"""Opt-in offline restore rehearsal, with the same interface as retain29."""
from retain29.check import OfflineRestore, RestoreMismatch


class CheckedRestore(OfflineRestore):
    def _check(self, con):
        # Parent checks run before handing over the transaction and again before commit.
        super()._check(con)
        # The owner dashboard accepts only whole days between 1 and 90 inclusive.
        config = con.execute("SELECT singleton, retention_days FROM main.settings").fetchmany(2)
        if (len(config) != 1 or config[0][0] != 1 or type(config[0][1]) is not int
                or not 1 <= config[0][1] <= 90):
            raise RestoreMismatch("Invalid retention configuration. Keep this copy offline.")
        # cleanup19_enqueue intentionally ignores demo records. Other values are unknown.
        invalid = con.execute("""SELECT 1 FROM main.events
                                 WHERE typeof(demo) <> 'integer' OR demo NOT IN (0, 1)
                                 LIMIT 1""").fetchone()
        if invalid:
            raise RestoreMismatch("Invalid event type. Keep this copy offline.")
