"""Forecasts with the current score of the person known.

    python examples/score_known.py

Two made-up cohorts, 25 followed participants in training. The score of the person is not used, is an input of the
models, or is an input and the starting point of the forecast. The line after them gives the error of the score itself,
carried forward unchanged, which is the reference for the third use. The last line compares the first two gains.
Intervals resample participants and training subsets together. Under a minute on 8 cores.
"""
import numpy as np

from anchored_forecast import Cohort, Evaluation, synthetic_cohort, vary_followup

BLOCKS = ('uptake_', 'volume_')

train = Cohort.from_tables(*synthetic_cohort(1600, seed=1), blocks=BLOCKS)
test = Cohort.from_tables(*synthetic_cohort(800, seed=2), blocks=BLOCKS)
test = test.rows(np.isfinite(test.score))                                 # the same people under each use of the score

print('Score of the person       without unpaired   with unpaired   error reduced by (95% interval)')
gains = {}                                                                # the same people, training subsets and resamples for every use
for use, label in (('ignore', 'not used'), ('input', 'input'), ('anchor', 'input and anchor')):
    table = vary_followup(train, test, sizes=[25], repeats=8, everyone=False, use_score=use, seed=0)
    result = Evaluation(table, resample_subsets=True, seed=0)
    b = result.means[25]                                                  # the estimate in the first row, then one row for each resample
    gains[use] = 100 * (1 - b.anchored / b.anchored_without_unpaired)
    error = result.errors().set_index('model').estimate
    r = result.reduction('anchored', 'anchored_without_unpaired').iloc[0]
    print(f"{label:<25} {error['anchored_without_unpaired']:16.2f} {error['anchored']:15.2f}   {r.estimate:6.1f}%  ({r.lower:.1f} to {r.upper:.1f})")
print(f"{'score carried forward':<25} {error['score_carried_forward']:32.2f}")
gap = gains['ignore'] - gains['input']
lo, hi = np.quantile(gap.iloc[1:], [0.025, 0.975])
print(f"{'not used minus input':<25} {gap.iloc[0]:41.1f} points  ({lo:.1f} to {hi:.1f})")
