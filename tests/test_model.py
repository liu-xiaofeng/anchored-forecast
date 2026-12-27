import unittest
from dataclasses import replace

import numpy as np

from anchored_forecast import AnchoredForecast, Cohort, Scale, Settings, standard_methods, synthetic_cohort, vary_followup, vary_unpaired
from anchored_forecast.learners import Ridge, person_weights, standardize
from anchored_forecast.model import RegionalStage, shuffle_scores

BLOCKS = ('uptake_', 'volume_')
FAST = Settings(trees=8)


def cohort(people, seed):
    return Cohort.from_tables(*synthetic_cohort(people, seed=seed), blocks=BLOCKS)


class Forecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = cohort(240, 5), cohort(60, 6)
        cls.model = AnchoredForecast(('all', 'none', 'scans', 'scores', 'shuffled'), settings=FAST).fit(cls.train)
        cls.made = cls.model.predict_all(cls.test)

    def test_weights_and_range(self):
        self.assertTrue(all(0 <= w <= 1 for w in self.model.weight.values()))
        self.assertTrue(self.made.to_numpy().min() >= 0 and self.made.to_numpy().max() <= 30)

    def test_forecast_is_anchor_plus_correction(self):
        p = self.model.parts(self.test)
        np.testing.assert_allclose(p.anchor + p.correction, p.forecast)
        np.testing.assert_allclose(p.anchor, self.made.cross_sectional)
        np.testing.assert_allclose(self.model.predict(self.test), self.made.anchored)

    def test_columns_are_matched_by_name(self):
        scans, assessments = synthetic_cohort(60, seed=6)
        order = np.random.default_rng(0).permutation(scans.columns)
        other = Cohort.from_tables(scans[order], assessments, blocks=BLOCKS)
        self.assertNotEqual(other.names, self.test.names)
        np.testing.assert_allclose(self.model.predict_all(other), self.made)
        np.testing.assert_allclose(self.model.predict(other), self.made.anchored)
        methods = [standard_methods(self.train, c, methods=('pretraining',)) for c in (self.test, other)]
        np.testing.assert_allclose(*methods)

    def test_other_columns_or_another_scale_are_refused(self):
        scans, assessments = synthetic_cohort(60, seed=6)
        wrong = [Cohort.from_tables(scans.rename(columns={'uptake_00': 'uptake_99'}), assessments, blocks=BLOCKS),
                 Cohort.from_tables(scans, assessments, blocks=BLOCKS, scale=Scale(0, 40, 40)),
                 replace(self.test, x=self.test.x[:, 1:], blocks=(self.test.x.shape[1] - 1,), names=None)]
        for c in wrong:
            for use in (self.model.predict, self.model.predict_all, lambda q: standard_methods(self.train, q)):
                with self.assertRaises(ValueError):
                    use(c)

    def test_the_score_of_the_person_is_not_used(self):
        other = replace(self.test, score=np.full(len(self.test.x), 3.), earlier=np.full(len(self.test.x), 9.))
        np.testing.assert_array_equal(self.model.predict_all(other), self.made)

    def test_the_cross_sectional_model_ignores_follow_up(self):
        t = self.train
        changed = replace(t, pair_score=np.random.default_rng(0).permutation(t.pair_score))
        again = AnchoredForecast(settings=FAST).fit(changed).predict_all(self.test)
        np.testing.assert_allclose(again.cross_sectional, self.made.cross_sectional)

    def test_unpaired_participants_reach_only_the_models_that_use_them(self):
        t = self.train
        rng = np.random.default_rng(0)
        u = t.unpaired
        x, score = t.x.copy(), t.score.copy()
        x[u] = rng.normal(size=x[u].shape)
        score[u] = rng.integers(0, 31, u.sum())
        again = AnchoredForecast(('all', 'none'), settings=FAST).fit(replace(t, x=x, score=score)).predict_all(self.test)
        same = [c for c in again if c.endswith('_without_unpaired')] + ['supervised', 'plain_average', 'training_mean']
        np.testing.assert_allclose(again[same], self.made[same])
        self.assertGreater(np.abs(again.anchored - self.made.anchored).max(), .1)

    def test_a_scale_on_which_high_is_worse(self):
        flip = lambda c: replace(c, score=30 - c.score, earlier=-c.earlier, pair_score=30 - c.pair_score, scale=Scale(0., 30., 0.))
        again = AnchoredForecast(('all', 'none'), settings=FAST).fit(flip(self.train)).predict_all(flip(self.test))
        np.testing.assert_allclose(30 - again, self.made[again.columns], atol=1e-8)

    def test_known_scores(self):
        known = np.isfinite(self.test.score)
        for use in ('input', 'anchor'):
            m = AnchoredForecast(use_score=use, settings=FAST).fit(self.train)
            start = m.parts(self.test).anchor.to_numpy()
            if use == 'anchor':
                np.testing.assert_allclose(start[known], self.test.score[known])
                np.testing.assert_allclose(start[~known], self.made.cross_sectional[~known])
            else:
                np.testing.assert_allclose(start, self.made.cross_sectional)


    def test_impairment_inputs(self):
        flip = lambda c: replace(c, score=30 - c.score, earlier=-c.earlier, pair_score=30 - c.pair_score, scale=Scale(0., 30., 0.))
        train, test = self.train.in_points_lost(), self.test.in_points_lost()
        every = np.arange(len(train.pair_scan))
        plain, more = (RegionalStage(replace(FAST, impairment_inputs=v)).fit(train, every, ('all', 'none'), None, 1) for v in (False, True))
        rows = np.arange(len(test.x))
        a, b = plain.inputs(test, rows), more.inputs(test, rows)
        for k in a:
            n = a[k].shape[1]
            self.assertEqual(b[k].shape[1], n + 2)
            np.testing.assert_allclose(b[k][:, :n - 1], a[k][:, :n - 1])                 # up to the cross-sectional model
            np.testing.assert_allclose(b[k][:, n], a[k][:, n - 1])                       # the change over the preceding two years
        # the two inputs are the forecasts of models trained on these indicators
        known = np.flatnonzero(np.isfinite(train.score))
        own = Ridge(FAST.anchor_penalty).fit(train.x[known], (train.score[known] > 0).astype(float), person_weights(train.person[known]))
        np.testing.assert_allclose(b['all'][:, -3], own.predict(test.x))
        self.assertTrue(((train.earlier >= 1) == (flip(self.train).earlier >= 1)).all())
        fit = AnchoredForecast(settings=replace(FAST, impairment_inputs=True)).fit
        np.testing.assert_allclose(30 - fit(flip(self.train)).predict(flip(self.test)), fit(self.train).predict(self.test), atol=1e-8)


class Nesting(unittest.TestCase):
    def test_no_model_behind_the_weight_has_seen_the_fold_it_predicts(self):
        train, seen = cohort(150, 7), []

        class Spy(RegionalStage):
            def fit(self, c, pairs, sources, shuffled, seed):
                self.folds = frozenset(c.fold[c.pair_scan[pairs]])
                return super().fit(c, pairs, sources, shuffled, seed)

            def inputs(self, c, rows):
                seen.append((self.folds, frozenset(c.fold[rows])))
                return super().inputs(c, rows)

        AnchoredForecast(settings=FAST, stage=lambda: Spy(FAST)).fit(train)
        self.assertTrue(all(not fitted & used for fitted, used in seen))
        sizes = sorted(len(fitted) for fitted, _ in seen)
        self.assertEqual(sizes, [3] * 20 + [4] * 5)                # each fold set aside, and the others cross-fitted without it

    def test_the_exchange_has_a_seed_of_its_own(self):
        train, test = cohort(150, 7), cohort(40, 8)
        run = lambda **kw: AnchoredForecast(('all', 'shuffled'), nested=False, settings=replace(FAST, **kw)).fit(train).predict_all(test)
        a, b = run(), run(shuffle_seed=1)
        same = [c for c in a if not c.endswith('_shuffled_scores')]
        np.testing.assert_array_equal(a[same], b[same])
        self.assertGreater(np.abs(a.cross_sectional_shuffled_scores - b.cross_sectional_shuffled_scores).max(), .01)
        np.testing.assert_array_equal(run(shuffle_seed=FAST.seed + 203), a)

    def test_too_few_folds(self):
        train = cohort(150, 7)
        one = train.keep_followed(np.unique(train.person[train.followed & (train.fold == 0)]))
        with self.assertRaises(ValueError):
            AnchoredForecast(settings=FAST).fit(one)


class FewScores(unittest.TestCase):
    """The cross-sectional estimate is constant when fewer than five people have a score, or all have the same one."""

    def check(self, change):
        train, test = cohort(100, 2), cohort(40, 3)
        train = train.keep_followed(train.followed_people[:25])
        train = replace(train, score=change(train))
        made = AnchoredForecast(('all', 'none'), settings=replace(FAST, trees=2)).fit(train).predict_all(test)
        self.assertTrue(np.isfinite(made.to_numpy()).all())
        np.testing.assert_allclose(made.direct_regression_free_anchor_without_unpaired, made.direct_regression_without_unpaired)

    def test_few_followed_people_have_a_score(self):
        for n in (0, 4):
            self.check(lambda c: np.where(c.unpaired | np.isin(c.person, c.followed_people[:n]), c.score, np.nan))

    def test_no_scores(self):
        self.check(lambda c: np.full_like(c.score, np.nan))

    def test_equal_scores(self):
        self.check(lambda c: np.full_like(c.score, 30.))


class Pieces(unittest.TestCase):
    def test_people_have_equal_weight(self):
        np.testing.assert_allclose(person_weights(np.array(['a', 'a', 'b'])), [.5, .5, 1.])

    def test_ridge_without_penalty_is_least_squares(self):
        rng = np.random.default_rng(0)
        x, w = rng.normal(size=(50, 3)), rng.random(50)
        y = 2 + x @ [1., -2., .5]
        np.testing.assert_allclose(Ridge(1e-9).fit(x, y, w).predict(x), y, atol=1e-6)

    def test_constant_input(self):
        rng = np.random.default_rng(0)
        x, w = np.c_[np.full(50, .1), rng.normal(size=(50, 2))], rng.random(50)
        y = rng.normal(size=50)
        for first in (0., 7.):
            m = Ridge(np.array([first, 5., 5.])).fit(x, y, w)
            self.assertEqual(m.coef[0], 0.)
            np.testing.assert_allclose(m.predict(x), Ridge(5.).fit(x[:, 1:], y, w).predict(x[:, 1:]))

    def test_shuffled_scores(self):
        c = cohort(150, 8)
        s = shuffle_scores(c, 1)
        np.testing.assert_array_equal(s[c.followed], c.score[c.followed])
        np.testing.assert_array_equal(np.isfinite(s), np.isfinite(c.score))
        np.testing.assert_array_equal(np.sort(s[c.unpaired]), np.sort(c.score[c.unpaired]))
        self.assertGreater(np.nansum(s != c.score), 10)

    def test_scores_stay_within_strata(self):
        c = cohort(150, 8)
        c = replace(c, stratum=np.where(np.unique(c.person, return_inverse=True)[1] % 2, 'a', 'b'))
        s = shuffle_scores(c, 1)
        for label in 'ab':
            rows = c.unpaired & (c.stratum == label)
            np.testing.assert_array_equal(np.sort(s[rows]), np.sort(c.score[rows]))
        self.assertGreater(np.nansum(s != c.score), 10)

    def test_penalty_centered_on_the_anchor(self):
        """Adding the anchor back to a ridge regression of the residual equals a ridge pulled toward a coefficient of one."""
        rng = np.random.default_rng(3)
        x, w = rng.normal(size=(60, 4)) * [1., 3., .5, 2.], rng.random(60)
        y, penalty = 2 + x @ [1., .4, -1., 0.] + rng.normal(size=60), 20.
        mean, sd = standardize(x, w)
        z, pull = (x - mean) / sd, np.array([0., sd[1], 0., 0.])
        beta = np.linalg.solve((z.T * w) @ z + penalty * np.eye(4), (z.T * w) @ (y - np.average(y, weights=w)) + penalty * pull)
        np.testing.assert_allclose(x[:, 1] + Ridge(penalty).fit(x, y - x[:, 1], w).predict(x), np.average(y, weights=w) + z @ beta)


class Experiment(unittest.TestCase):
    def test_sizes_and_nested_subsets(self):
        train, test = cohort(150, 9), cohort(60, 10)
        used = []

        def fit(c, query):
            used.append(set(c.followed_people))
            return AnchoredForecast(settings=FAST, nested=False).fit(c).predict_all(query)

        t = vary_followup(train, test, sizes=(25, 40), repeats=2, fit=fit, jobs=1)
        n = len(train.followed_people)
        self.assertEqual(sorted(map(len, used)), [25, 25, 40, 40, n])
        self.assertEqual(sum(a < b for a in used for b in used if len(a) == 25 and len(b) == 40), 2)
        self.assertEqual(len(t), 5 * len(test.pair_scan))
        with self.assertRaises(ValueError):
            vary_followup(train, train)

    def test_number_of_unpaired(self):
        train, test = cohort(150, 9), cohort(60, 10)
        t = vary_unpaired(train, test, followed=25, sizes=(20,), repeats=2, jobs=1, settings=FAST, nested=False)
        ref = vary_followup(train, test, sizes=(25,), repeats=2, everyone=False, jobs=1, settings=FAST, nested=False)
        np.testing.assert_allclose(t.unpaired_all, ref.anchored)
        np.testing.assert_allclose(t.unpaired_0, ref.anchored_without_unpaired)
        self.assertGreater(np.abs(t.unpaired_20 - t.unpaired_0).max(), 1e-3)
        self.assertEqual(t.groupby('repeat').size().tolist(), [len(test.pair_scan)] * 2)
        names = np.unique(train.person[train.unpaired])[:7]
        kept = train.keep_unpaired(names)
        self.assertEqual(set(kept.person[kept.unpaired]), set(names))
        self.assertEqual(set(kept.followed_people), set(train.followed_people))

    def test_unpaired_participants_can_be_varied_with_all_follow_up(self):
        train, test = cohort(120, 5), cohort(40, 6)
        scored = len(np.unique(train.person[train.unpaired & np.isfinite(train.score)]))
        options = dict(repeats=2, jobs=1, settings=FAST, nested=False)
        t = vary_unpaired(train, test, followed=None, sizes=(10, scored, scored + 1), **options)
        self.assertEqual(set(t.followed), {len(train.followed_people)})
        self.assertIn(f'unpaired_{scored}', t)
        self.assertNotIn(f'unpaired_{scored + 1}', t)
        one, two = (t[t.repeat == r] for r in (0, 1))
        np.testing.assert_allclose(one.unpaired_all, two.unpaired_all)                              # the same training data
        self.assertGreater(np.abs(one.unpaired_10.to_numpy() - two.unpaired_10.to_numpy()).max(), 1e-3)      # other unpaired participants
        for wrong in (dict(followed=0), dict(followed=1000), dict(repeats=0), dict(sizes=(-1,))):
            with self.assertRaises(ValueError):
                vary_unpaired(train, test, **{**options, **wrong})

    def test_standard_methods(self):
        train, test = cohort(150, 11), cohort(40, 12)
        made = standard_methods(train, test, ('surrogate_labels', 'pretraining', 'multitask'))
        u = train.unpaired
        noise = replace(train, score=np.where(u, np.random.default_rng(0).permutation(train.score), train.score))
        again = standard_methods(noise, test, ('surrogate_labels', 'pretraining', 'multitask'))
        same = [c for c in made if c.endswith('_without_unpaired')]
        self.assertEqual(len(same), 3)
        np.testing.assert_allclose(made[same], again[same])
        self.assertTrue(np.isfinite(made.to_numpy()).all())


if __name__ == '__main__':
    unittest.main()
