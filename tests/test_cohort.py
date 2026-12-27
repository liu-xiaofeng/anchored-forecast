import unittest

import numpy as np
import pandas as pd

from anchored_forecast import Cohort, Scale, synthetic_cohort


def tables(days, date=lambda d: d):
    """One person with a scan on day 0 and assessments on the given days, and four people with one scan."""
    scans = pd.DataFrame([dict(scan='a0', person='a', date=date(0), uptake_1=1., volume_1=2.)]
                         + [dict(scan=f'{p}0', person=p, date=date(0), uptake_1=0., volume_1=1.) for p in 'bcde'])
    tests = pd.DataFrame([dict(person='a', date=date(d), score=float(s)) for d, s in days])
    return scans, tests


class Windows(unittest.TestCase):
    def of(self, *days):
        c = Cohort.from_tables(*tables(days), blocks=('uptake_', 'volume_'))
        return c.score[c.person == 'a'][0], c.pair_score.tolist()

    def test_intervals_are_checked_separately_for_each_scan(self):
        scans, a = tables([(-180, 26), (548, 23)])
        scans = pd.concat([scans, scans.iloc[:1].assign(date=15, scan='a1')], ignore_index=True)
        c = Cohort.from_tables(scans, a.assign(date_end=[-150, 578]))
        np.testing.assert_allclose(c.score[c.person == 'a'], [26, np.nan], equal_nan=True)
        self.assertEqual(c.scan[c.pair_scan].tolist(), ['a0'])
        self.assertEqual(c.pair_score.tolist(), [23])

    def test_right_bound_and_calendar_dates(self):
        origin = pd.Timestamp('2001-01-01')
        date = lambda x: origin + pd.Timedelta(days=x)
        scans, a = tables([(-60, 26), (-10, 24), (900, 23), (885, 21)], date)
        a['date_end'] = [pd.NaT, date(1), date(914), date(913)]
        c = Cohort.from_tables(scans, a)
        self.assertEqual(c.score[c.person == 'a'][0], 26)
        self.assertEqual(c.pair_score.tolist(), [21])

    def test_nearest_earlier_midpoint_and_boundaries(self):
        scans, a = tables([(-745, 29), (-735, 28), (-550, 25), (0, 26)])
        c = Cohort.from_tables(scans, a.assign(date_end=[-715, -735, -547, np.nan]))
        self.assertEqual(c.earlier[c.person == 'a'][0], -3)
        c = Cohort.from_tables(scans, a.iloc[2:].assign(date_end=[-547, np.nan]))
        self.assertTrue(np.isnan(c.earlier[c.person == 'a'][0]))

    def test_invalid_interval(self):
        scans, a = tables([(0, 26)])
        with self.assertRaisesRegex(ValueError, 'date_end'):
            Cohort.from_tables(scans, a.assign(date_end=-1))

    def test_same_visit(self):
        for day, counted in ((-181, False), (-180, True), (0, True), (1, False)):
            self.assertEqual(np.isfinite(self.of((day, 27))[0]), counted, day)

    def test_the_latest_same_visit_score_counts(self):
        self.assertEqual(self.of((-150, 25), (-10, 28))[0], 28)

    def test_pairs(self):
        for day, counted in ((547, 0), (548, 1), (913, 1), (914, 0)):
            self.assertEqual(len(self.of((day, 27))[1]), counted, day)

    def test_every_assessment_in_the_window_forms_a_pair(self):
        self.assertEqual(sorted(self.of((600, 27), (800, 25))[1]), [25, 27])

    def test_earlier_change(self):
        c = Cohort.from_tables(*tables([(-730, 29), (-5, 26), (-900, 30)]))
        self.assertEqual(c.earlier[c.person == 'a'][0], -3)

    def test_earlier_score_nearest_to_day_730(self):
        earlier = lambda *days: Cohort.from_tables(*tables([*days, (0, 26)]))
        c = earlier((-731, 29), (-730, 27))
        self.assertEqual(c.earlier[c.person == 'a'][0], -1)
        c = earlier((-731, 29), (-729, 27))                      # equally near: the earlier one
        self.assertEqual(c.earlier[c.person == 'a'][0], -3)

    def test_an_assessment_listed_twice_counts_once(self):
        self.assertEqual(self.of((-10, 28), (700, 27), (700, 27)), (28, [27]))

    def test_two_scores_on_one_date_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'different scores'):
            self.of((700, 27), (700, 25))

    def test_scores_outside_the_scale_are_refused(self):
        for score in (-1, 31, 99):
            with self.assertRaisesRegex(ValueError, 'outside the scale'):
                self.of((700, score))
        self.assertEqual(self.of((700, 0), (800, 30))[1], [0, 30])

    def test_missing_scores_are_left_out(self):
        self.assertEqual(self.of((700, float('nan')), (700, 25))[1], [25])

    def test_calendar_dates(self):
        days = [(-20, 26), (700, 24)]
        a = Cohort.from_tables(*tables(days))
        b = Cohort.from_tables(*tables(days, lambda d: str(pd.Timestamp('2020-01-01') + pd.Timedelta(days=d))[:10]))
        np.testing.assert_array_equal(a.score, b.score)
        np.testing.assert_array_equal(a.pair_score, b.pair_score)


class Subsets(unittest.TestCase):
    def setUp(self):
        self.cohort = Cohort.from_tables(*synthetic_cohort(120, seed=3), blocks=('uptake_', 'volume_'))

    def test_followed_and_unpaired(self):
        c = self.cohort
        self.assertFalse(set(c.person[c.unpaired]) & set(c.person[c.pair_scan]))
        self.assertEqual(c.summary()['followed'] + c.summary()['unpaired'], c.summary()['people'])

    def test_keep_followed_removes_the_others(self):
        c = self.cohort
        some = c.followed_people[:20]
        s = c.keep_followed(some)
        self.assertEqual(set(s.followed_people), set(some))
        self.assertEqual(set(s.person[s.unpaired]), set(c.person[c.unpaired]))
        self.assertEqual(len(set(s.person)), 20 + c.summary()['unpaired'])

    def test_pairs_keep_their_scan(self):
        c = self.cohort
        s = c.keep_followed(c.followed_people[::2])
        at = {k: i for i, k in enumerate(c.scan)}
        old = {(c.scan[i], y) for i, y in zip(c.pair_scan, c.pair_score)}
        for i, y in zip(s.pair_scan, s.pair_score):
            self.assertIn((s.scan[i], y), old)
            np.testing.assert_array_equal(s.x[i], c.x[at[s.scan[i]]])

    def test_a_person_is_in_one_fold(self):
        self.assertEqual(pd.Series(self.cohort.fold).groupby(self.cohort.person).nunique().max(), 1)
        self.assertEqual(set(self.cohort.fold), set(range(5)))

    def test_blocks(self):
        self.assertEqual(self.cohort.blocks, (40, 80))
        with self.assertRaises(ValueError):
            Cohort.from_tables(*synthetic_cohort(20), blocks=('uptake_', 'missing_'))


class Scales(unittest.TestCase):
    def test_round_trip(self):
        for scale, score, lost in ((Scale(), 26., 4.), (Scale(0., 18., 0.), 3., 3.), (Scale(10., 50., 50.), 20., 30.)):
            self.assertEqual(scale.lost(score), lost)
            self.assertEqual(scale.score(lost), score)

    def test_forecasts_stay_on_the_scale(self):
        np.testing.assert_array_equal(Scale().score(np.array([-2., 35.])), [30., 0.])
        with self.assertRaises(ValueError):
            Scale(0., 30., 15.)


if __name__ == '__main__':
    unittest.main()
