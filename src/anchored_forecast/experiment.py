"""The experiments of the article: vary the number of followed or of unpaired participants and leave everything else unchanged."""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .model import AnchoredForecast


def subsets(cohort, sizes=(25, 50, 100, 200, 400, 800), repeats=20, seed=0, everyone=True):
    """Nested random subsets of the followed participants, and once all of them if `everyone`: (size, repeat, names)."""
    people = cohort.followed_people
    for r in range(repeats):
        order = np.random.default_rng((seed, r)).permutation(people)
        for n in sizes:
            if n < len(people):
                yield n, r, order[:n]
    if everyone:
        yield len(people), 0, people


def vary_followup(train, test, sizes=(25, 50, 100, 200, 400, 800), repeats=20, fit=None, seed=0, everyone=True,
                  jobs=None, **model):
    """Forecasts of the test pairs from models trained with few or many followed participants.

    The unpaired participants are the same in every condition. Returns one row per test pair, size and repeat with
    the columns followed, repeat, person, same_visit, observed and one column per model. `model` is passed to
    AnchoredForecast, for example sources=('all', 'none'). Another function of (train, test) that returns one
    column per model can be given as `fit`. The last size is every followed participant, unless `everyone` is False.
    """
    if set(train.person) & set(test.person):
        raise ValueError('training and test participants overlap')
    fit = fit or _anchored(model)
    query = test.like(train).rows(np.isin(np.arange(len(test.x)), test.pair_scan))

    def one(n, r, names):
        made = fit(train.keep_followed(names), query)
        out = pd.DataFrame(dict(followed=n, repeat=r, person=query.person[query.pair_scan], same_visit=query.score[query.pair_scan],
                                observed=query.pair_score))
        return pd.concat([out, made.iloc[query.pair_scan].reset_index(drop=True)], axis=1)

    jobs = jobs or min(8, os.cpu_count() or 1)
    # the largest fits first, so that no worker is left with one at the end
    plan = sorted(subsets(train, sizes, repeats, seed, everyone), key=lambda s: -s[0])
    parts = Parallel(n_jobs=jobs)(delayed(one)(*s) for s in plan)
    return pd.concat(parts, ignore_index=True).sort_values(['followed', 'repeat'], kind='stable', ignore_index=True)


def vary_unpaired(train, test, followed=25, sizes=(25, 50, 100, 200, 400, 800), repeats=20, seed=0, jobs=None, **model):
    """Forecasts of the test pairs from models trained with few or many unpaired participants.

    Every repeat draws `followed` followed participants (None: all of them, in every repeat), and nested subsets of the
    unpaired participants who have a same-visit score. The other participants are removed. A size above the number of
    these participants is left out. Returns one row per test pair and repeat, as vary_followup, with
    the columns unpaired_0, unpaired_25 and so on, and unpaired_all for all unpaired participants, with or without a score.
    """
    if set(train.person) & set(test.person):
        raise ValueError('training and test participants overlap')
    query = test.like(train).rows(np.isin(np.arange(len(test.x)), test.pair_scan))
    scored, people = np.unique(train.person[train.unpaired & np.isfinite(train.score)]), train.followed_people
    followed = len(people) if followed is None else followed
    if not 0 < followed <= len(people) or min(sizes, default=0) < 0 or repeats < 1:
        raise ValueError(f'followed lies between 1 and {len(people)}, sizes are not negative and there is at least one repeat')

    def one(n, r, names):
        few = train.keep_followed(names)
        order = np.random.default_rng((seed, r, 1)).permutation(scored)
        groups = {str(m): order[:m] for m in (0, *sizes) if m <= len(scored)}
        cohorts = {**{k: few.keep_unpaired(v) for k, v in groups.items()}, 'all': few}
        made = {f'unpaired_{k}': AnchoredForecast(**model).fit(c).predict(query)[query.pair_scan] for k, c in cohorts.items()}
        return pd.DataFrame(dict(followed=n, repeat=r, person=query.person[query.pair_scan], same_visit=query.score[query.pair_scan],
                                 observed=query.pair_score, **made))

    if followed < len(people):
        plan = list(subsets(train, (followed,), repeats, seed, everyone=False))
    else:
        plan = [(followed, r, people) for r in range(repeats)]
    return pd.concat(Parallel(n_jobs=jobs or min(8, os.cpu_count() or 1))(delayed(one)(*s) for s in plan), ignore_index=True)


def _anchored(options):
    options = dict(dict(sources=('all', 'none')), **options)

    def fit(train, query):
        model = AnchoredForecast(**options).fit(train)
        return model.predict_all(query).assign(**{f'weight_{k}': v for k, v in model.weight.items()})
    return fit
