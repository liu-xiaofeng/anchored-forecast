"""A forecast from same-visit scores alone.

    python examples/without_followup.py

Two made-up cohorts. The cross-sectional model is trained on every visit with a score, on the first visit of every
participant, or on the first visit of the unpaired participants alone, one scan and one score from each. Its error is
compared with that of the training mean and of the anchored forecast with all follow-up. Under a minute on 8 cores.
"""
import numpy as np
import pandas as pd

from anchored_forecast import Cohort, Evaluation, Settings, synthetic_cohort, vary_followup
from anchored_forecast.learners import Ridge, person_weights

BLOCKS = ('uptake_', 'volume_')

train = Cohort.from_tables(*synthetic_cohort(1600, seed=1), blocks=BLOCKS)
test = Cohort.from_tables(*synthetic_cohort(800, seed=2), blocks=BLOCKS)
table = vary_followup(train, test, sizes=[])                              # all followed participants

first = ~pd.Series(train.person).duplicated().to_numpy()                  # the scans of a person are in order of date
visits = {'every visit': np.ones(len(first), bool), 'first visit of everyone': first, 'first visit, unpaired': first & train.unpaired}
print('Cross-sectional model trained on      people   visits')
for name, keep in visits.items():
    rows = keep & np.isfinite(train.score)                                # a first visit without a score is not replaced by a later one
    model = Ridge(Settings().anchor_penalty).fit(train.x[rows], train.score[rows], person_weights(train.person[rows]))
    table[name] = np.clip(model.predict(test.x), test.scale.low, test.scale.high)[test.pair_scan]
    print(f'{name:<36} {len(np.unique(train.person[rows])):7,} {rows.sum():8,}')

result = Evaluation(table)
error = result.errors().set_index('model').estimate
print('\nTraining mean, error', round(error['training_mean'], 2), '   anchored forecast with all follow-up', round(error['anchored'], 2))
print('\nCross-sectional model trained on      error   share of the gain (95% interval)')
for name in visits:
    s = result.share_without_followup(name)
    print(f"{name:<36} {error[name]:6.2f} {100 * s['estimate']:8.0f}%  ({100 * s['lower']:.0f} to {100 * s['upper']:.0f})")
