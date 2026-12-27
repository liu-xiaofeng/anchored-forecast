import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

from anchored_forecast import synthetic_cohort
from anchored_forecast.cli import main, report


class CommandLine(unittest.TestCase):
    def test_predict_and_curve(self):
        with tempfile.TemporaryDirectory() as folder:
            f = {k: str(Path(folder) / f'{k}.csv') for k in ('scans', 'tests', 'new', 'out', 'pairs')}
            scans, tests = synthetic_cohort(160, seed=1)
            new, _ = synthetic_cohort(10, seed=2)
            scans.to_csv(f['scans'], index=False)
            tests.to_csv(f['tests'], index=False)
            new.to_csv(f['new'], index=False)
            text = io.StringIO()
            with redirect_stdout(text):
                main(['predict', f['scans'], f['tests'], f['new'], '--blocks', 'uptake_', 'volume_', '--out', f['out']])
                main(['curve', f['scans'], f['tests'], '--blocks', 'uptake_', 'volume_', '--sizes', '25', '--repeats', '1', '--jobs', '2',
                      '--out', f['pairs']])
            made = pd.read_csv(f['out'])
            self.assertEqual(set(made.scan), set(new.scan))
            self.assertTrue(made.forecast.between(0, 30).all())
            self.assertIn('Weight of the correction', text.getvalue())
            self.assertIn('mean absolute error', text.getvalue())
            self.assertIn('anchored_without_unpaired', pd.read_csv(f['pairs']))

    def test_correction_is_measured_from_the_start_of_the_forecast(self):
        t = pd.DataFrame(dict(person=[1, 2, 3], followed=25, repeat=0, observed=0., same_visit=1., anchored=2., anchored_without_unpaired=3.,
                              supervised=3., cross_sectional=4., score_carried_forward=1., training_mean=5.))
        self.assertIn('75.0%', report(t, samples=20))
        text = report(t, samples=20, start='score_carried_forward')
        self.assertIn('-300.0%', text)
        self.assertNotIn('same-visit scores alone', text)


if __name__ == '__main__':
    unittest.main()
