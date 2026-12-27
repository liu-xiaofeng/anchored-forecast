"""Recognition of people who lose points.

    python examples/loss_of_points.py

Two made-up cohorts, 25 and 400 followed participants in training, forecasts from the scan alone. The first columns give
the area under the curve for a loss of three points or more when people are ranked by their forecast. The others give the
share of pairs of people with the same current score that a forecast puts in the order of their later scores. In both, one
half is chance. Under a minute on 8 cores.
"""
import numpy as np

from anchored_forecast import Cohort, loss_auc, ordering, synthetic_cohort, vary_followup

BLOCKS = ('uptake_', 'volume_')
MODELS = ('anchored_without_unpaired', 'anchored', 'cross_sectional')

train = Cohort.from_tables(*synthetic_cohort(1600, seed=1), blocks=BLOCKS)
test = Cohort.from_tables(*synthetic_cohort(800, seed=2), blocks=BLOCKS)
test = test.rows(np.isfinite(test.score))                                 # people whose current score is known

table = vary_followup(train, test, sizes=[25, 400], repeats=8, everyone=False, seed=0)
table = table.drop_duplicates(['followed', 'repeat', 'person'])           # one scan for each person
print('                 loss of 3 points or more          same score, right order')
print(' followed   ' + '  '.join(['without', 'anchored', 'cross-sect.'] * 2))
for n, t in table.groupby('followed'):
    values = [np.mean([f(r.observed, r[m], r.same_visit) for _, r in t.groupby('repeat')]) for f in (loss_auc, ordering) for m in MODELS]
    print(f'{n:9d}   ' + '  '.join(f'{v:{w}.2f}' for v, w in zip(values, (7, 8, 11) * 2)))
one = table[(table.followed == 25) & (table.repeat == 0)]
print(f'Ranked by the current score alone, the area is {loss_auc(one.observed, one.same_visit, one.same_visit):.2f}.')
