"""Standard ways of learning from the same records, each in a simple form with one hyperparameter.

pseudo_labels      a model of the pairs assigns a follow-up score to the scans of unpaired participants and is refitted to both
surrogate_labels   the same-visit scores of unpaired participants stand in for their follow-up scores
pretraining        ridge regression on the pairs, with coefficients shrunk toward those of the cross-sectional model
multitask          same-visit and follow-up scores fitted jointly, with shared and task-specific coefficients

The hyperparameter is chosen by cross-validation over the folds of the training pairs.
"""
import numpy as np
import pandas as pd
from scipy.linalg import solve

from .learners import Ridge, Trees, person_weights, standardize

SHARE = (.03, .1, .3, 1.)                                               # weight of a person with an assigned or stand-in score
PENALTY = (100., 300., 1000., 3000., 10000., 30000., 100000.)
GRID = {'pseudo_labels': SHARE, 'surrogate_labels': SHARE, 'pretraining': PENALTY, 'multitask': PENALTY}
BASE = 250.


def _average(x, y, w, q):
    """Mean of a ridge regression and a tree ensemble."""
    return (Ridge(BASE).fit(x, y, w).predict(q) + Trees().fit(x, y, w).predict(q)) / 2


def _records(cohort, pairs):
    """Pairs, visits with a same-visit score, and scans of unpaired participants, each with weights."""
    rows = cohort.pair_scan[pairs]
    weights = lambda i: person_weights(cohort.person[i])
    pool = np.flatnonzero(np.isin(cohort.person, cohort.person[rows]) | cohort.unpaired)
    scored = pool[np.isfinite(cohort.score[pool])]
    alone = np.flatnonzero(cohort.unpaired)
    return dict(x=cohort.x[rows], y=cohort.pair_score[pairs], w=weights(rows),
                xs=cohort.x[scored], ys=cohort.score[scored], ws=weights(scored), new=cohort.unpaired[scored],
                xu=cohort.x[alone], wu=weights(alone))


def _fit(method, r, q):
    """Forecasts of q for every value of the hyperparameter."""
    x, y, w = r['x'], r['y'], r['w']
    if method == 'pseudo_labels':
        if not len(r['xu']):
            return [_average(x, y, w, q)] * len(SHARE)
        assigned = _average(x, y, w, r['xu'])
        return [_average(np.r_[x, r['xu']], np.r_[y, assigned], np.r_[w, s * r['wu']], q) for s in SHARE]
    if method == 'surrogate_labels':
        new = r['new']
        return [Ridge(BASE).fit(np.r_[x, r['xs'][new]], np.r_[y, r['ys'][new]], np.r_[w, s * r['ws'][new]]).predict(q) for s in SHARE]
    mean, sd = standardize(r['xs'], r['ws'])
    zs, z, zq = ((v - mean) / sd for v in (r['xs'], x, q))
    p = z.shape[1]
    level, y0, z0 = np.average(r['ys'], weights=r['ws']), np.average(y, weights=w), np.average(z, axis=0, weights=w)
    z, zq = z - z0, zq - z0
    cross, future = (zs.T * r['ws']) @ zs, (z.T * w) @ z
    to_now, to_later = (zs.T * r['ws']) @ (r['ys'] - level), (z.T * w) @ (y - y0)
    if method == 'pretraining':
        shared = solve(cross + BASE * np.eye(p), to_now, assume_a='pos')
        return [y0 + zq @ (shared + solve(future + a * np.eye(p), to_later - future @ shared, assume_a='pos')) for a in PENALTY]
    out = []
    for a in PENALTY:
        gram = np.block([[cross + future + BASE * np.eye(p), future], [future, future + a * np.eye(p)]])
        v = solve(gram, np.r_[to_now + to_later, to_later], assume_a='pos')
        out.append(y0 + zq @ (v[:p] + v[p:]))
    return out


def _choose(method, cohort, query):
    fold = cohort.fold[cohort.pair_scan]
    w = person_weights(cohort.person[cohort.pair_scan])
    every = np.arange(len(fold))
    error = np.zeros(len(GRID[method]))
    for f in np.unique(fold):
        hold = fold == f
        made = _fit(method, _records(cohort, every[~hold]), cohort.x[cohort.pair_scan[hold]])
        error += [np.sum(w[hold] * (cohort.pair_score[hold] - p) ** 2) for p in made]
    return _fit(method, _records(cohort, every), query)[int(error.argmin())]


def standard_methods(train, query, methods=tuple(GRID)):
    """Forecasts of the scans of `query` by every method, with and without the unpaired participants of `train`.

    Without them, pseudo_labels is the plain average of the supervised models and surrogate_labels a ridge regression.
    Can be passed to experiment.vary_followup as `fit`.
    """
    scale, query, out = train.scale, query.like(train), {}
    for suffix, cohort in (('', train.in_points_lost()), ('_without_unpaired', train.without_unpaired().in_points_lost())):
        for m in methods:
            out[m + suffix] = scale.score(_choose(m, cohort, query.x))
    return pd.DataFrame(out)
