"""Generated timing controls only."""
from unittest import TestCase
from unittest.mock import patch

from .timing import summarize, encoder, cadence


def samples(fps=25,seconds=10):
    return [(i/fps,1/fps) for i in range(round(fps*seconds))]


class TimingAdvice(TestCase):
    def test_absent_input_stays_unknown(self):
        self.assertIn("30 fps limit",encoder(30))
        self.assertIn("frame rate unknown",encoder(None))
        self.assertIn("frame rate unknown",encoder(241))
        self.assertEqual(summarize([]),{"state":"unknown"})

    def test_slow_but_continuous_is_measured(self):
        for fps in (5,8,10,12):
            row=summarize(samples(fps))
            self.assertEqual(row["state"],"low")
            self.assertAlmostEqual(row["fps"],fps)
            self.assertNotIn("counts",row)

    def test_constant_unsupported_and_short(self):
        for series in (samples(29.97),samples(18),samples(30,9),samples(30,61)):
            row=summarize(series)
            self.assertEqual(row["state"],"outside")
            self.assertNotIn("counts",row)

    def test_reject_dropped_duplicate_and_conflicting_times(self):
        seq=samples()
        for series in (seq[:7]+seq[8:],seq[:7]+seq[6:],seq[1:],
                    [(t,1/30) for t,_ in seq],[(float("nan"),1/25)]+seq[1:]):
            self.assertEqual(summarize(series),{"state":"irregular"})

    def test_distinct_counts_only_inside_existing_clock_contract(self):
        for fps in cadence.RATES:
            row=summarize(samples(fps))
            self.assertEqual(row,dict(state="observed",fps=fps,seconds=10,
                                      counts={"10":100,"15":143}))

    def test_duplicate_indices_or_mismatched_native_pts_suppress_measurement(self):
        for grid in ([[0,0,0,0],[3,0,0,0]],[[0,0,.5,0]],[[0,1000,40,0]],[]):
            with patch.object(cadence,"grid",return_value=grid):
                self.assertEqual(summarize(samples()),{"state":"irregular"})
