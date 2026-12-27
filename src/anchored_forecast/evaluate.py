"""Errors, and intervals for their differences.

Errors are averaged within participants over pairs and training subsets, then over participants. One set of bootstrap
samples is used for all models and sizes, so that intervals of differences respect the pairing. The samples are drawn from
the participants, or with resample_subsets=True from the participants and from the training subsets.
"""
import numpy as np
import pandas as pd

KEYS = ('followed', 'repeat', 'person', 'same_visit', 'observed')
LOSS = {'mse': np.square, 'mae': np.abs}


def models_of(table):
    return [c for c in table if c not in KEYS and not c.startswith('weight_')]


class Evaluation:
    """Scores of a table of forecasts from experiment.vary_followup.

        e = Evaluation(table)
        e.errors()
        e.reduction('anchored', 'anchored_without_unpaired')

    resample_subsets=True also resamples the repeats. Sizes with the same number of repeats share the draws.
    """

    def __init__(self, table, metric='mse', samples=2000, seed=0, resample_subsets=False):
        self.models = models_of(table)
        loss = LOSS[metric](table[self.models].sub(table.observed, axis=0))
        each = loss.groupby([table.followed, table.repeat, table.person]).mean()
        per = each.groupby(['followed', 'person']).mean()
        self.people = np.unique(table.person)
        self.sizes = sorted(table.followed.unique().tolist())
        n = len(self.people)
        # the first row holds equal weights and gives the estimate, the others are bootstrap samples
        rng = np.random.default_rng(seed)
        draw = lambda size: np.vstack([np.ones(size), rng.multinomial(size, np.full(size, 1 / size), size=samples)]) / size
        weights, by_repeat = draw(n), {}
        self.means = {k: pd.DataFrame(weights @ per.loc[k].loc[self.people].to_numpy(), columns=self.models) for k in self.sizes}
        for k in self.sizes if resample_subsets else ():
            repeats = each.loc[k].index.unique('repeat').sort_values()
            if len(repeats) == 1:                               # a single fit leaves only the participants to resample
                continue
            cube = each.loc[k].reindex(pd.MultiIndex.from_product([self.people, repeats], names=['person', 'repeat']).swaplevel()).to_numpy()
            if np.isnan(cube).any():
                raise ValueError('to resample subsets, every repeat needs a forecast of every person')
            if len(repeats) not in by_repeat:                   # repeats are nested across sizes, which then share the draws
                by_repeat[len(repeats)] = draw(len(repeats))
            means = (weights @ cube.reshape(n, -1)).reshape(len(weights), len(repeats), -1)
            self.means[k] = pd.DataFrame(np.einsum('br,brm->bm', by_repeat[len(repeats)], means), columns=self.models)
        self.subsets = each.groupby(['followed', 'repeat']).mean()

    def errors(self):
        """Mean error of every model at every number of followed participants."""
        rows = [dict(followed=n, model=m, **_interval(self.means[n][m])) for n in self.sizes for m in self.models]
        return pd.DataFrame(rows)

    def reduction(self, model, reference):
        """Percentage by which the error of `model` is below that of `reference`, trained with the same pairs."""
        rows = []
        for n in self.sizes:
            b, s = self.means[n], self.subsets.loc[n]
            rows.append(dict(followed=n, model=model, reference=reference, **_interval(100 * (1 - b[model] / b[reference])),
                             better=int((s[model] < s[reference]).sum()), subsets=len(s)))
        return pd.DataFrame(rows)

    def share_without_followup(self, model='cross_sectional', full='anchored', reference='training_mean'):
        """Gain of a model over the training mean, divided by the gain of the anchored forecast with all follow-up."""
        b = self.means[self.sizes[-1]]
        return _interval((b[reference] - b[model]) / (b[reference] - b[full]))


def calibration_slope(observed, forecast, person):
    """Slope of observed on forecast scores after averaging within participants. One means well calibrated."""
    t = pd.DataFrame(dict(o=observed, f=forecast, p=person)).groupby('p').mean()
    return float(np.cov(t.f, t.o, ddof=0)[0, 1] / t.f.var(ddof=0))


def ordering(observed, forecast, same_visit, loss=None):
    """Among people with equal same-visit scores, the share of pairs of people that a forecast orders correctly.

    One row per person, on a scale where higher scores are better. All pairs of people with different later scores count,
    or, with `loss`, only those in which one person lost at least that number of points and the other did not. A tied
    forecast counts one half. One half is chance.
    """
    observed, forecast, same_visit = (np.asarray(v, float) for v in (observed, forecast, same_visit))
    i, j = np.triu_indices(len(observed), 1)
    differ = observed[i] != observed[j]
    if loss is not None:
        lost = same_visit - observed >= loss
        differ = lost[i] != lost[j]
    keep = (same_visit[i] == same_visit[j]) & differ
    agree = np.sign(observed[i] - observed[j])[keep] * np.sign(forecast[i] - forecast[j])[keep]
    return float(np.mean((agree > 0) + .5 * (agree == 0))) if keep.any() else np.nan


def loss_auc(observed, forecast, same_visit, points=3, by='forecast'):
    """Area under the receiver-operating-characteristic curve for a loss of `points` or more since the same-visit score.

    One row per person, on a scale where higher scores are better. by='forecast' ranks people by their forecast, lowest
    first. by='loss' ranks them by the loss that the forecast predicts from their same-visit score. A tie counts one half.
    """
    observed, forecast, same_visit = (np.asarray(v, float) for v in (observed, forecast, same_visit))
    lost = same_visit - observed >= points
    risk = {'forecast': -forecast, 'loss': same_visit - forecast}[by]
    d = risk[lost][:, None] - risk[~lost]
    return float(np.mean((d > 0) + .5 * (d == 0))) if d.size else np.nan


def _interval(values):
    values = np.asarray(values)
    low, high = np.quantile(values[1:], [.025, .975])
    return dict(estimate=float(values[0]), lower=float(low), upper=float(high))
