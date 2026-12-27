import unittest

import numpy as np
import pandas as pd

from anchored_forecast import Evaluation, calibration_slope, loss_auc, ordering


class Errors(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        rows = []
        for n, repeats in ((25, 3), (90, 1)):
            for r in range(repeats):
                for i in range(60):
                    for _ in range(1 + i % 3):                       # people differ in their number of pairs
                        y = rng.normal(26, 3)
                        rows.append(dict(followed=n, repeat=r, person=f'p{i}', same_visit=np.nan, observed=y, good=y + rng.normal(0, 1),
                                         poor=y + rng.normal(0, 2), training_mean=26., weight_all=.5))
        self.table = pd.DataFrame(rows)

    def test_people_count_equally(self):
        t = self.table[self.table.followed == 25]
        by_hand = ((t.good - t.observed) ** 2).groupby([t.repeat, t.person]).mean().groupby('person').mean().mean()
        e = Evaluation(self.table).errors().set_index(['followed', 'model'])
        self.assertAlmostEqual(e.loc[(25, 'good'), 'estimate'], by_hand)
        self.assertNotIn('weight_all', e.index.get_level_values(1))

    def test_reduction(self):
        e = Evaluation(self.table)
        r = e.reduction('good', 'poor')
        self.assertTrue((r.lower < r.estimate).all() and (r.estimate < r.upper).all() and (r.lower > 0).all())
        self.assertEqual(r.subsets.tolist(), [3, 1])
        self.assertEqual(e.reduction('good', 'good')[['estimate', 'lower', 'upper']].abs().to_numpy().max(), 0)

    def test_subsets_can_be_resampled_with_the_people(self):
        plain, both = Evaluation(self.table), Evaluation(self.table, resample_subsets=True)
        for n in both.sizes:
            np.testing.assert_allclose(both.means[n].iloc[0], plain.means[n].iloc[0])
        np.testing.assert_array_equal(both.means[90], plain.means[90])                    # a single fit
        t = self.table[self.table.followed == 25]
        loss = ((t.good - t.observed) ** 2).groupby([t.person, t.repeat]).mean().unstack()
        rng = np.random.default_rng(0)
        w, v = (rng.multinomial(k, np.full(k, 1 / k), size=2000) / k for k in (60, 3))
        np.testing.assert_allclose(both.means[25].good[1:], [a @ loss.to_numpy() @ b for a, b in zip(w, v)])
        with self.assertRaises(ValueError):
            Evaluation(self.table[(self.table.repeat < 2) | (self.table.person != 'p0')], resample_subsets=True)

    def test_sizes_share_the_draws(self):
        t = self.table[self.table.followed == 25]
        t = pd.concat([t, t.assign(followed=50)])
        e = Evaluation(t, resample_subsets=True)
        np.testing.assert_allclose(e.means[25], e.means[50])

    def test_share(self):
        s = Evaluation(self.table).share_without_followup('good', 'good')
        self.assertAlmostEqual(s['estimate'], 1.)


class Summaries(unittest.TestCase):
    def test_calibration_slope(self):
        f = np.arange(10.)
        self.assertAlmostEqual(calibration_slope(3 + 1.5 * f, f, np.arange(10)), 1.5)

    def test_ordering(self):
        same = [28, 28, 28, 20]
        self.assertEqual(ordering([25, 27, 29, 10], [1, 2, 3, 9], same), 1.)
        self.assertEqual(ordering([25, 27, 29, 10], [3, 2, 1, 9], same), 0.)
        self.assertEqual(ordering([25, 27, 29, 10], [1, 1, 1, 9], same), .5)
        self.assertEqual(ordering([25, 27, 29, 10], [1, 3, 2, 9], same), 2 / 3)
        self.assertEqual(ordering([25, 27, 29, 10], [1, 3, 2, 9], same, loss=3), 1.)       # only the first of the three lost three points
        self.assertEqual(ordering([25, 27, 29, 10], [2, 3, 1, 9], same, loss=3), .5)
        self.assertTrue(np.isnan(ordering([25, 27, 29, 10], [1, 3, 2, 9], same, loss=4)))

    def test_loss_auc(self):
        same, later = [30, 28, 29, 25], [26, 28, 26, 24]                      # the first and the third lost three points or more
        self.assertEqual(loss_auc(later, [20, 28, 21, 25], same), 1.)
        self.assertEqual(loss_auc(later, [30, 20, 29, 21], same), 0.)
        self.assertEqual(loss_auc(later, [25, 25, 25, 25], same), .5)
        self.assertEqual(loss_auc(later, [27, 28, 26, 24], same), .5)         # a low forecast of someone who started low
        self.assertEqual(loss_auc(later, [27, 28, 26, 24], same, by='loss'), 1.)
        self.assertTrue(np.isnan(loss_auc(later, later, same, points=9)))

    def test_loss_auc_agrees_with_scikit_learn(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(0)
        same = rng.integers(20, 31, 200)
        later, forecast = same - rng.integers(-1, 6, 200), same - rng.integers(0, 5, 200)
        self.assertAlmostEqual(loss_auc(later, forecast, same), roc_auc_score(same - later >= 3, -forecast))
        self.assertAlmostEqual(loss_auc(later, forecast, same, by='loss'), roc_auc_score(same - later >= 3, same - forecast))


if __name__ == '__main__':
    unittest.main()
