"""A made-up cohort, for trying the code. No value comes from a real participant.

Disease severity follows from a pathology that also drives later decline. Regional uptake shows mostly the pathology,
regional volume mostly the damage done so far, and both vary between people for other reasons. Part of a person's
reserve against damage shows in the images. Cognition stays near the top of a 30-point scale until damage exceeds
reserve. Some people leave before a follow-up assessment.
"""
import numpy as np
import pandas as pd

REGIONS = 40


def synthetic_cohort(people=1500, followed=.5, visits=2, seed=0, noise=.5, decline=.3, reserve=.9):
    """Tables of scans and assessments in the format of Cohort.from_tables.

    followed   probability that a person is assessed again about two years after a scan
    noise      noise of a regional measurement
    decline    damage added over two years, per unit of pathology
    reserve    spread of the reserve that shows in the images
    """
    rng = np.random.default_rng(seed)
    pattern = np.random.default_rng(1)                                   # the anatomy is the same in every cohort
    load = {k: pattern.gamma(2., .5, REGIONS) for k in ('uptake', 'volume')}
    shared = {k: pattern.normal(size=(6, REGIONS)) for k in load}
    scans, tests = [], []
    for i in range(people):
        person = f'{seed}-{i:05d}'
        pathology = rng.beta(1.1, 1.9) * 3.2
        habit = {k: rng.normal(size=6) for k in load}
        held = reserve * habit['volume'][:3].sum() / 3 ** .5 + rng.normal(0, .3)
        damage, day = max(0., pathology - .9 + rng.normal(0, .45)), rng.integers(0, 2000)
        stays = rng.random() < followed
        speed = decline * max(0., pathology - .8) * rng.lognormal(0, .35)
        for v in range(rng.integers(1, visits + 1)):
            now = damage + speed * v
            signal = dict(uptake=pathology + .15 * v, volume=-now)
            values = {f'{k}_{j:02d}': x for k in load for j, x in enumerate(
                .16 * load[k] * signal[k] + .1 * habit[k] @ shared[k] + rng.normal(0, noise, REGIONS))}
            scans.append(dict(scan=f'{person}-{v}', person=person, date=day, **values))
            if rng.random() < .9:
                tests.append(dict(person=person, date=day - rng.integers(0, 120), score=_score(now - held, rng)))
            if stays:
                tests.append(dict(person=person, date=day + rng.integers(600, 860), score=_score(now + speed - held, rng)))
            day += 1400
    return pd.DataFrame(scans), pd.DataFrame(tests)


def _score(damage, rng):
    """Whole points on a 30-point scale: little is lost until the damage is large."""
    lost = 1.15 * np.log1p(np.exp(2.2 * (damage - .55))) + rng.exponential(.9)
    return float(np.clip(np.round(30 - lost), 0, 30))
