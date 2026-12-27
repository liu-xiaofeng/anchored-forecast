"""The anchored forecast.

    forecast(x) = a(x) + weight * c(x)

The anchor a(x) is a cross-sectional model, trained on every visit with a same-visit score, whether or not
the person was followed. The correction c(x) is trained on pairs to predict the follow-up score minus the
anchor. The weight lies between 0 and 1 and is estimated by nested cross-validation, so that the correction
is used only as far as the pairs support it.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .learners import Components, Ridge, Trees, person_weights

# What unpaired participants supply under each name:
# (whose scans define the principal components, whose same-visit scores train the cross-sectional model)
SOURCES = {'all': ('everyone', 'everyone'),
           'none': ('followed', 'followed'),
           'scans': ('everyone', 'followed'),
           'scores': ('followed', 'everyone'),
           'shuffled': ('everyone', 'shuffled')}
SUFFIX = {'all': '', 'none': '_without_unpaired', 'scans': '_scans_only', 'scores': '_scores_only', 'shuffled': '_shuffled_scores'}
USES = ('ignore', 'input', 'anchor')


@dataclass(frozen=True)
class Settings:
    """Hyperparameters of the article, chosen by cross-validation within its training participants."""
    covariate_penalty: float = 8.
    block_penalties: tuple = (150., 250.)       # of the nested inputs; the last ones are used if there are fewer blocks
    anchor_penalty: float = 250.
    correction_penalty: float = 35.
    components: int = 12
    trees: int = 96
    impairment_inputs: bool = False             # two more inputs, used in the article for the CDR sum of boxes; see RegionalStage
    seed: int = 13703
    shuffle_seed: int = None                    # of the exchange of scores alone; by default it follows from `seed`


class RegionalStage:
    """First stage: the models whose forecasts are the inputs of the correction.

    Columns: a ridge regression and a tree ensemble for each nested input (covariates only, then each block of
    measurements), a ridge regression on principal components, the cross-sectional model, and the change over
    the preceding two years. All of them but the last three are fitted to pairs only.

    Many people have the best score on a scale such as the Clinical Dementia Rating sum of boxes. With
    `Settings(impairment_inputs=True)` the cross-sectional model is followed by an estimate of whether any point
    is lost, and the change by an estimate of whether at least one point was lost over the preceding two years.
    """

    def __init__(self, settings=Settings()):
        self.settings = settings

    def layout(self, cohort):
        """Number of supervised columns, and the column of the anchor."""
        n = 2 * (len(cohort.blocks) + 1)
        return n, n + 1

    def fit(self, cohort, pairs, sources, shuffled, seed):
        s, self.sources = self.settings, tuple(sources)
        rows, y = cohort.pair_scan[pairs], cohort.pair_score[pairs]
        w = person_weights(cohort.person[rows])
        followed = np.flatnonzero(np.isin(cohort.person, cohort.person[rows]))
        pool = {'followed': followed, 'everyone': np.r_[followed, np.flatnonzero(cohort.unpaired)]}
        pool['shuffled'] = pool['everyone']
        penalties = _penalties(s, len(cohort.blocks))
        design = _constant(cohort.covariates)
        self.supervised = []
        for width, penalty in zip((0,) + cohort.blocks, penalties):
            x = np.c_[design[rows], cohort.x[rows, :width]]
            self.supervised.append((width, Ridge(penalty).fit(x, y, w), Trees(s.trees, seed=seed).fit(x, y, w)))
        parts = {SOURCES[k] for k in self.sources}
        self.projected = {k: Components(s.correction_penalty, s.components).fit(
            cohort.x[rows], design[rows], y, w, cohort.x[pool[k]], person_weights(cohort.person[pool[k]])) for k in {p for p, _ in parts}}
        scores = {c: shuffled if c == 'shuffled' else cohort.score for _, c in parts}
        self.current = {k: self._cross_sectional(cohort, pool[k], v) for k, v in scores.items()}
        self.earlier = self._cross_sectional(cohort, followed, cohort.earlier)
        if s.impairment_inputs:                       # scores are points lost here
            self.impaired = {k: self._cross_sectional(cohort, pool[k], _indicator(v, v > 0)) for k, v in scores.items()}
            self.declined = self._cross_sectional(cohort, followed, _indicator(cohort.earlier, cohort.earlier >= 1))
        return self

    def _cross_sectional(self, cohort, pool, values):
        rows = pool[np.isfinite(values[pool])]
        if len(np.unique(cohort.person[rows])) < 5:
            return None
        return Ridge(self.settings.anchor_penalty).fit(cohort.x[rows], values[rows], person_weights(cohort.person[rows]))

    def inputs(self, cohort, rows):
        """Matrix of first-stage forecasts for each source of supervision."""
        x, design = cohort.x[rows], _constant(cohort.covariates)[rows]
        columns = [model.predict(np.c_[design, x[:, :width]]) for width, *models in self.supervised for model in models]
        # with fewer than five people to learn from, no points lost, or no change, takes the place of the estimate
        estimate = lambda model: np.zeros(len(x)) if model is None else model.predict(x)
        projected = {k: m.predict(x, design) for k, m in self.projected.items()}
        current = {k: estimate(m) for k, m in self.current.items()}
        now, before = {k: [v] for k, v in current.items()}, [estimate(self.earlier)]
        if self.settings.impairment_inputs:
            now = {k: v + [estimate(self.impaired[k])] for k, v in now.items()}
            before.append(estimate(self.declined))
        return {k: np.column_stack(columns + [projected[SOURCES[k][0]]] + now[SOURCES[k][1]] + before) for k in self.sources}


class AnchoredForecast:
    """Anchored forecast and the models it is compared with, fitted to the same pairs.

    sources    what unpaired participants supply: 'all' (scans and scores), 'none', 'scans', 'scores', or
               'shuffled' (scores exchanged between unpaired participants whose scored scans have the same
               strata, if the cohort has any). Several can be fitted together
    use_score  use of the same-visit score of the person to be forecast: 'ignore', 'input' (an input of the
               correction, while the anchor still comes from imaging) or 'anchor' (the score is the anchor)
    nested     estimate the weight with every input rebuilt inside each validation split
    stage      the first stage; see RegionalStage and transformer.TransformerStage

    After fitting, `weight` holds the weight of the correction for each source.
    """

    def __init__(self, sources=('all',), use_score='ignore', nested=True, settings=Settings(), stage=None):
        self.sources = (sources,) if isinstance(sources, str) else tuple(sources)
        if not set(self.sources) <= set(SOURCES) or use_score not in USES:
            raise ValueError(f'sources are {sorted(SOURCES)}; use_score is one of {USES}')
        self.use_score, self.nested, self.settings = use_score, nested, settings
        self.stage = stage or (lambda: RegionalStage(settings))

    # --------------------------------------------------------------------------------------------- fit
    def fit(self, cohort):
        self.columns = cohort.rows(np.zeros(len(cohort.x), bool))            # no scan, only the order of the columns
        cohort, seed = self._prepare(cohort), self.settings.seed
        self.fold = cohort.fold[cohort.pair_scan]
        folds = np.unique(self.fold)
        if len(folds) < 2:
            raise ValueError('followed participants are needed in at least two folds')
        y, w = cohort.pair_score, person_weights(cohort.person[cohort.pair_scan])
        exchange = seed + 203 if self.settings.shuffle_seed is None else self.settings.shuffle_seed
        shuffled = shuffle_scores(cohort, exchange) if 'shuffled' in self.sources else None
        every = np.arange(len(y))
        inner = self._crossfit(cohort, every, shuffled, lambda f: seed + f)
        self.first = self.stage().fit(cohort, every, self.sources, shuffled, seed + 5)
        self.n_supervised, self.column = self.first.layout(cohort)
        self.mean = np.average(y, weights=w)
        any_source = inner[self.sources[0]]
        ridge = lambda x, target: Ridge(self.settings.correction_penalty).fit(x, target, w)
        self.supervised = ridge(any_source[:, :self.n_supervised], y) if self.n_supervised > 1 else None
        self.no_scan = ridge(any_source[:, :2], y) if self.n_supervised > 1 else None
        self.direct, self.free, self.correction, self.weight = {}, {}, {}, {}
        penalties = np.full(any_source.shape[1], float(self.settings.correction_penalty))
        penalties[self.column] = 0.
        predicted = self._nested_prediction(cohort, shuffled, inner) if self.nested and len(folds) > 2 else None
        for k in self.sources:
            x, anchor = self._anchor(cohort, cohort.pair_scan, inner[k])
            rest = y - anchor
            self.direct[k], self.correction[k] = ridge(inner[k], y), ridge(x, rest)
            self.free[k] = Ridge(penalties).fit(inner[k], y, w)
            guess = predicted[k] if predicted else self._plain_prediction(x, rest, w)
            size = np.sum(w * guess ** 2)
            self.weight[k] = float(np.clip(np.sum(w * rest * guess) / size, 0., 1.)) if size > 0 else 0.
        return self

    def _prepare(self, cohort):
        cohort = cohort.in_points_lost()
        return cohort if self.use_score == 'ignore' else score_as_covariate(cohort)

    def _crossfit(self, cohort, pairs, shuffled, seed):
        """First-stage forecasts of each pair from models that did not see its fold."""
        out = {}
        for f in np.unique(self.fold[pairs]):
            hold = self.fold[pairs] == f
            model = self.stage().fit(cohort, pairs[~hold], self.sources, shuffled, seed(int(f)))
            for k, x in model.inputs(cohort, cohort.pair_scan[pairs[hold]]).items():
                out.setdefault(k, np.full((len(pairs), x.shape[1]), np.nan))[hold] = x
        return out

    def _anchor(self, cohort, rows, inputs):
        """Inputs of the correction, and the anchor."""
        estimate = inputs[:, self.column]
        if self.use_score == 'ignore':
            return inputs, estimate
        score = np.where(np.isfinite(cohort.score[rows]), cohort.score[rows], estimate)
        return np.c_[inputs, score], score if self.use_score == 'anchor' else estimate

    def _nested_prediction(self, cohort, shuffled, inner):
        """Cross-validated prediction of the residual. No model behind it has seen the fold it predicts."""
        y, w = cohort.pair_score, person_weights(cohort.person[cohort.pair_scan])
        out = {k: np.zeros(len(y)) for k in self.sources}
        for f in np.unique(self.fold):
            hold = self.fold == f
            others = np.flatnonzero(~hold)
            rebuilt = self._crossfit(cohort, others, shuffled, lambda g: self.settings.seed + 1000 + 10 * int(f) + g)
            for k in self.sources:
                x, anchor = self._anchor(cohort, cohort.pair_scan[others], rebuilt[k])
                model = Ridge(self.settings.correction_penalty).fit(x, y[others] - anchor, w[others])
                out[k][hold] = model.predict(self._anchor(cohort, cohort.pair_scan[hold], inner[k][hold])[0])
        return out

    def _plain_prediction(self, x, rest, w):
        out = np.zeros(len(rest))
        for f in np.unique(self.fold):
            hold = self.fold == f
            out[hold] = Ridge(self.settings.correction_penalty).fit(x[~hold], rest[~hold], w[~hold]).predict(x[hold])
        return out

    # ----------------------------------------------------------------------------------------- predict
    def parts(self, cohort, source=None):
        """Anchor, forecast, and the difference that the weighted correction makes, for every scan."""
        source, scale = source or self.sources[0], cohort.scale
        cohort = self._prepare(cohort.like(self.columns))
        rows = np.arange(len(cohort.x))
        x, anchor = self._anchor(cohort, rows, self.first.inputs(cohort, rows)[source])
        forecast = scale.score(anchor + self.weight[source] * self.correction[source].predict(x))
        return pd.DataFrame(dict(scan=cohort.scan, anchor=scale.score(anchor), correction=forecast - scale.score(anchor), forecast=forecast))

    def predict(self, cohort):
        """Anchored forecast of every scan."""
        return self.parts(cohort).forecast.to_numpy()

    def predict_all(self, cohort):
        """Every forecast that this fit provides, one column per model.

        anchored           the anchored forecast; a suffix names what unpaired participants supplied
        cross_sectional    the cross-sectional model alone, which uses no pair
        direct_regression  the follow-up score regressed on the inputs of the correction, without an anchor;
                           `direct_regression_free_anchor` has no penalty on the cross-sectional estimate
        supervised         supervised model of the pairs
        plain_average      mean of a ridge regression and a tree ensemble fitted to the pairs
        training_mean      mean follow-up score of the training pairs
        """
        scale, cohort = cohort.scale, self._prepare(cohort.like(self.columns))
        rows = np.arange(len(cohort.x))
        inputs, out = self.first.inputs(cohort, rows), {}
        for k in self.sources:
            x, anchor = self._anchor(cohort, rows, inputs[k])
            out['anchored' + SUFFIX[k]] = anchor + self.weight[k] * self.correction[k].predict(x)
            out['cross_sectional' + SUFFIX[k]] = inputs[k][:, self.column]
            out['direct_regression' + SUFFIX[k]] = self.direct[k].predict(inputs[k])
            out['direct_regression_free_anchor' + SUFFIX[k]] = self.free[k].predict(inputs[k])
        x, n = inputs[self.sources[0]], self.n_supervised
        out['supervised'] = self.supervised.predict(x[:, :n]) if n > 1 else x[:, 0]
        if n > 1:
            out['plain_average'] = x[:, n - 2:n].mean(1)
        if self.use_score != 'ignore':
            out['supervised_no_scan'] = self.no_scan.predict(x[:, :2]) if n > 1 else np.full(len(x), self.mean)
            out['score_carried_forward'] = self._anchor(cohort, rows, x)[0][:, -1]
        out['training_mean'] = np.full(len(x), self.mean)
        return pd.DataFrame({k: scale.score(v) for k, v in out.items()})


# --------------------------------------------------------------------------------------------- helpers
def score_as_covariate(cohort):
    """Add the same-visit score to the covariates, as points below the best score, with an indicator of its presence."""
    known = np.isfinite(cohort.score)
    lost = np.where(known, cohort.scale.lost(cohort.score), 0.)
    return replace(cohort, covariate_names=None, covariates=np.c_[_constant(cohort.covariates), known, lost, np.sqrt(lost), known & (lost == 0.)])


def shuffle_scores(cohort, seed):
    """Exchange complete sequences of same-visit scores between unpaired people with the same number of scored scans.

    With strata, the scored scans of the two people also have the same strata in the same order.
    """
    rows = np.flatnonzero(cohort.unpaired & np.isfinite(cohort.score))
    alike = {}
    for person in np.unique(cohort.person[rows]):
        own = rows[cohort.person[rows] == person]
        alike.setdefault(len(own) if cohort.stratum is None else tuple(cohort.stratum[own]), []).append(own)
    rng, out = np.random.default_rng(seed), cohort.score.copy()
    for group in alike.values():
        group = np.array(group)
        out[group] = cohort.score[group[rng.permutation(len(group))]]
    return out


def _indicator(values, condition):
    """1 or 0, and NaN where the value is unknown."""
    return np.where(np.isfinite(values), condition, np.nan)


def _constant(covariates):
    """A model without covariates still needs one column."""
    return covariates if covariates.shape[1] else np.ones((len(covariates), 1))


def _penalties(settings, blocks):
    if blocks > len(settings.block_penalties):
        raise ValueError(f'Settings.block_penalties needs one penalty for each of the {blocks} blocks')
    return (settings.covariate_penalty,) + tuple(settings.block_penalties[-blocks:])
