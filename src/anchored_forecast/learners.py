"""The small set of regressions that every model is built from. Each person has the same total weight."""
import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesRegressor


def person_weights(person):
    """One over the number of rows of the person."""
    _, index, n = np.unique(person, return_inverse=True, return_counts=True)
    return 1. / n[index]


def standardize(x, w):
    """Weighted mean and standard deviation of each column. A constant column gets a deviation of one."""
    mean = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    return mean, np.where(sd < 1e-7, 1., sd)


class Ridge:
    """Weighted ridge regression on standardized inputs, with an intercept that is not penalized.

    penalty is one number, or one for each input. A constant input gets a coefficient of zero.
    """

    def __init__(self, penalty):
        self.penalty = penalty

    def fit(self, x, y, w):
        x, y, w = (np.asarray(v, float) for v in (x, y, w))
        self.mean, self.sd = standardize(x, w)
        self.level = np.average(y, weights=w)
        z = (x - self.mean) / self.sd
        z[:, np.ptp(x, axis=0) == 0] = 0.
        gram = (z.T * w) @ z
        gram.flat[::len(gram) + 1] += self.penalty
        empty = np.flatnonzero(gram.diagonal() == 0)            # constant and without a penalty
        gram[empty, empty] = 1.
        self.coef = solve(gram, (z.T * w) @ (y - self.level), assume_a='pos')
        return self

    def predict(self, x):
        return (np.asarray(x, float) - self.mean) / self.sd @ self.coef + self.level


class Trees:
    """Extremely randomized trees, shallow and with small leaves."""

    def __init__(self, trees=96, leaf=3, depth=5, features=.6, seed=0):
        self.model = ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=leaf, max_depth=depth, max_features=features,
                                         random_state=seed, n_jobs=1)

    def fit(self, x, y, w):
        self.model.fit(x, y, sample_weight=w)
        return self

    def predict(self, x):
        return self.model.predict(x)


class Components:
    """Ridge regression on covariates and the leading principal components of a set of scans.

    The scans that define the components need no score.
    """

    def __init__(self, penalty, components=12):
        self.ridge, self.components = Ridge(penalty), components

    def fit(self, x, covariates, y, w, pool, pool_weights):
        self.mean, self.sd = standardize(pool, pool_weights)
        z = (pool - self.mean) / self.sd
        self.axes = np.linalg.eigh((z.T * pool_weights) @ z)[1][:, -self.components:]
        self.ridge.fit(self._design(x, covariates), y, w)
        return self

    def _design(self, x, covariates):
        return np.c_[covariates, (x - self.mean) / self.sd @ self.axes]

    def predict(self, x, covariates):
        return self.ridge.predict(self._design(x, covariates))
