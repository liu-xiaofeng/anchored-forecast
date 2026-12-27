"""Scans and assessments of a cohort, turned into the two kinds of supervision.

A scan with an assessment about two years later forms a pair. A scan with an assessment at the same visit
has a same-visit score. A participant is followed if any scan forms a pair, and unpaired otherwise.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

RESERVED = ('scan', 'person', 'date', 'fold', 'stratum')


@dataclass(frozen=True)
class Scale:
    """Range of a cognitive scale and the score of a person without impairment."""
    low: float = 0.
    high: float = 30.
    best: float = 30.

    def __post_init__(self):
        if self.best not in (self.low, self.high):
            raise ValueError('the best score must be one end of the scale')

    def lost(self, score):
        """Points below the best score."""
        return np.abs(self.best - score)

    def score(self, lost):
        """The score that corresponds to a number of points lost, kept within the scale."""
        lost = np.clip(lost, 0., self.high - self.low)
        return self.best - lost if self.best == self.high else self.best + lost


@dataclass(frozen=True)
class Windows:
    """Days relative to the scan in which an assessment counts, both ends included."""
    same_visit: tuple = (-180, 0)
    follow_up: tuple = (548, 913)
    earlier: tuple = (-913, -548)


@dataclass(frozen=True)
class Cohort:
    """Arrays with one row per scan, and the pairs that point to them.

    x            measurements, ordered so that the first `blocks[0]` columns are the first nested input, and so on
    covariates   variables such as age and sex, or no column
    score        same-visit score, NaN where there is none
    earlier      same-visit score minus the score about two years before, NaN where unknown
    pair_scan    row of the scan of each pair
    pair_score   follow-up score of each pair
    stratum      label of each scan, such as its study and tracer. Used only when scores are exchanged as a control
    names        names of the measurements, and `covariate_names` those of the covariates. With them, a new cohort is
                 matched to the training data by name
    """
    x: np.ndarray
    person: np.ndarray
    fold: np.ndarray
    score: np.ndarray
    earlier: np.ndarray
    pair_scan: np.ndarray
    pair_score: np.ndarray
    covariates: np.ndarray = None
    blocks: tuple = None
    scale: Scale = field(default_factory=Scale)
    scan: np.ndarray = None
    stratum: np.ndarray = None
    names: tuple = None
    covariate_names: tuple = None

    def __post_init__(self):
        n = len(self.x)
        fill = dict(covariates=np.empty((n, 0)), blocks=(self.x.shape[1],), scan=np.arange(n))
        for name, value in fill.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if self.blocks[-1] != self.x.shape[1] or list(self.blocks) != sorted(set(self.blocks)):
            raise ValueError('blocks must increase and end at the number of measurements')
        if not (np.isfinite(self.x).all() and np.isfinite(self.covariates).all() and np.isfinite(self.pair_score).all()):
            raise ValueError('measurements, covariates and follow-up scores must be finite')
        if pd.DataFrame(dict(p=self.person, f=self.fold)).groupby('p').f.nunique().gt(1).any():
            raise ValueError('all scans of a person must be in one fold')
        for names, values in ((self.names, self.x), (self.covariate_names, self.covariates)):
            if names is not None and len(names) != values.shape[1]:
                raise ValueError('one name is expected for each column')

    # ------------------------------------------------------------------------------------------ people
    @property
    def followed(self):
        """Scans of followed participants."""
        return np.isin(self.person, self.person[self.pair_scan])

    @property
    def unpaired(self):
        """Scans of unpaired participants."""
        return ~self.followed

    @property
    def followed_people(self):
        return np.unique(self.person[self.pair_scan])

    def summary(self):
        scored = np.isfinite(self.score)
        count = lambda rows: len(np.unique(self.person[rows]))
        return dict(scans=len(self.x), people=count(slice(None)), pairs=len(self.pair_scan),
                    followed=count(self.followed), unpaired=count(self.unpaired),
                    followed_with_score=count(self.followed & scored), unpaired_with_score=count(self.unpaired & scored))

    # ----------------------------------------------------------------------------------------- subsets
    def rows(self, keep):
        """The cohort restricted to a mask of scans, with the pairs of those scans."""
        keep = np.asarray(keep, bool)
        new = np.cumsum(keep) - 1
        pairs = keep[self.pair_scan]
        take = {k: getattr(self, k)[keep] for k in ('x', 'person', 'fold', 'score', 'earlier', 'covariates', 'scan')}
        if self.stratum is not None:
            take['stratum'] = self.stratum[keep]
        return replace(self, **take, pair_scan=new[self.pair_scan[pairs]], pair_score=self.pair_score[pairs])

    def people(self, names):
        return self.rows(np.isin(self.person, names))

    def keep_followed(self, names):
        """Keep these followed participants and every unpaired one. The other followed participants are removed."""
        return self.rows(self.unpaired | np.isin(self.person, names))

    def keep_unpaired(self, names):
        """Keep these unpaired participants and every followed one. The other unpaired participants are removed."""
        return self.rows(self.followed | np.isin(self.person, names))

    def without_unpaired(self):
        return self.rows(self.followed)

    def like(self, other):
        """This cohort with its columns in the order of another one. The two need the same columns and the same scale."""
        if self.scale != other.scale:
            raise ValueError('the two cohorts use different scales')
        x, names = _match(self.x, self.names, other.x, other.names, 'measurements')
        covariates, covariate_names = _match(self.covariates, self.covariate_names, other.covariates, other.covariate_names, 'covariates')
        return replace(self, x=x, names=names, covariates=covariates, covariate_names=covariate_names, blocks=other.blocks)

    def in_points_lost(self):
        """The same cohort with every score given as points below the best score. Models are fitted in this form."""
        sign = -1. if self.scale.best == self.scale.high else 1.
        return replace(self, score=self.scale.lost(self.score), earlier=sign * self.earlier, pair_score=self.scale.lost(self.pair_score),
                       scale=Scale(0., self.scale.high - self.scale.low, 0.))

    # ------------------------------------------------------------------------------------- from tables
    @classmethod
    def from_tables(cls, scans, assessments, blocks=None, covariates=(), scale=Scale(), windows=Windows(), folds=5, seed=0):
        """Build a cohort from two tables.

        scans        columns scan, person, date and one column per measurement. An optional column `fold` gives
                     the cross-validation fold of each person, otherwise people are divided at random. An
                     optional column `stratum` limits the exchange of scores (see `sources` of AnchoredForecast)
        assessments  columns person, date, score, and optionally date_end, the last day on which an assessment
                     with an uncertain date can have been made. It lies in a window if all its days do
        blocks       lists of measurement columns, or prefixes of their names. Models are fitted to the first
                     list, to the first two lists together, and so on. By default all measurements form one block
        covariates   names of columns of `scans` that hold covariates such as age

        Dates are calendar dates or numbers of days. An assessment listed twice counts once. Different scores of a
        person on one date, and scores outside the range of the scale, raise an error.
        """
        z = scans.copy()
        z['date'], when = _days(z.date), _days(assessments.date)
        z = z.sort_values(['person', 'date', 'scan'], kind='stable').reset_index(drop=True)
        if z.scan.duplicated().any():
            raise ValueError('one row per scan is expected')
        names = [c for c in z if c not in RESERVED and c not in covariates]
        groups = _blocks(names, blocks)
        if 'fold' in z:
            fold = z.fold.to_numpy(int)
        else:
            people = np.random.default_rng(seed).permutation(np.unique(z.person))
            fold = z.person.map(dict(zip(people, np.arange(len(people)) % folds))).to_numpy(int)
        end = when
        if 'date_end' in assessments and assessments.date_end.notna().any():
            if pd.api.types.is_numeric_dtype(assessments.date) != pd.api.types.is_numeric_dtype(assessments.date_end):
                raise ValueError('date and date_end are calendar dates, or both numbers of days')
            end = _days(assessments.date_end).fillna(when)
            if (end < when).any():
                raise ValueError('date_end precedes date')
        a = _assessments(assessments.assign(date=when, date_end=end)[['person', 'date', 'date_end', 'score']], scale)
        m = z[['person', 'date']].assign(row=np.arange(len(z))).merge(a, on='person', suffixes=('', '_seen'))
        m['days'] = m.date_seen - m.date
        m['last_day'] = m.date_end - m.date
        inside = lambda window: m[(m.days >= window[0]) & (m.last_day <= window[1])]
        now = inside(windows.same_visit).sort_values(['last_day', 'days'], kind='stable').drop_duplicates('row', keep='last')
        old = inside(windows.earlier)
        center = np.trunc(np.mean(windows.earlier))                             # a whole day, -730 by default; of two equally near scores the earlier one
        old = old.assign(gap=(old.days + old.last_day - 2 * center).abs()).sort_values(['gap', 'days', 'last_day'], kind='stable').drop_duplicates('row')
        later = inside(windows.follow_up).sort_values(['row', 'days', 'last_day'], kind='stable')
        score, before = np.full(len(z), np.nan), np.full(len(z), np.nan)
        score[now.row], before[old.row] = now.score, old.score
        names = [c for g in groups for c in g]
        return cls(x=z[names].to_numpy(float), person=z.person.to_numpy(str), fold=fold, score=score,
                   earlier=score - before, pair_scan=later.row.to_numpy(int), pair_score=later.score.to_numpy(float),
                   covariates=z[list(covariates)].to_numpy(float), blocks=tuple(np.cumsum([len(g) for g in groups]).tolist()),
                   scale=scale, scan=z.scan.to_numpy(), stratum=z.stratum.to_numpy(str) if 'stratum' in z else None,
                   names=tuple(names), covariate_names=tuple(covariates))


def _days(date):
    """Calendar dates as whole numbers of days. Numbers are left as they are."""
    if pd.api.types.is_numeric_dtype(date):
        return date.astype(float)
    return (pd.to_datetime(date) - pd.Timestamp('1970-01-01')).dt.days.astype(float)


def _assessments(table, scale):
    """Assessments with a person, a date and a score, each listed once."""
    a = table.dropna().drop_duplicates()
    outside = ~a.score.between(scale.low, scale.high)
    if outside.any():
        raise ValueError(f'{outside.sum()} scores lie outside the scale, which runs from {scale.low:g} to {scale.high:g}')
    several = a.duplicated(['person', 'date', 'date_end'], keep=False)
    if several.any():
        raise ValueError(f"{len(a[several].drop_duplicates(['person', 'date']))} dates hold different scores of one person. Keep one score for each date")
    return a


def _match(values, names, wanted, wanted_names, what):
    """Columns in the wanted order. Without names, only their number can be compared."""
    if names is None or wanted_names is None:
        if values.shape[1] != wanted.shape[1]:
            raise ValueError(f'{wanted.shape[1]} {what} are expected, not {values.shape[1]}')
        return values, names
    if sorted(names) != sorted(wanted_names):
        raise ValueError(f'the {what} differ from those of the training data: {sorted(set(names) ^ set(wanted_names))[:5]}')
    return values[:, [names.index(c) for c in wanted_names]], wanted_names


def _blocks(names, blocks):
    if not blocks:
        return [names]
    groups = [[c for c in names if c.startswith(b)] if isinstance(b, str) else list(b) for b in blocks]
    used = [c for g in groups for c in g]
    if not all(groups) or len(set(used)) != len(used) or not set(used) <= set(names):
        raise ValueError('every block needs at least one measurement, and no measurement can be in two blocks')
    return groups
