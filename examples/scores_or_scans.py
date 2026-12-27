"""The two parts of the records of unpaired participants: their scans, and the scores attached to them.

    python examples/scores_or_scans.py

Two made-up cohorts. With 25 followed participants in training, the unpaired participants supply everything, nothing,
only their scans, only their scored scans, or scans with scores exchanged between people. Under a minute on 8 cores.
"""
from anchored_forecast import Cohort, Evaluation, synthetic_cohort, vary_followup

BLOCKS = ('uptake_', 'volume_')

train = Cohort.from_tables(*synthetic_cohort(1600, seed=1), blocks=BLOCKS)
test = Cohort.from_tables(*synthetic_cohort(800, seed=2), blocks=BLOCKS)
table = vary_followup(train, test, sizes=[25], repeats=8, everyone=False,
                      sources=('all', 'none', 'scans', 'scores', 'shuffled'))
result = Evaluation(table)

print('Unpaired participants supply        error reduced by (95% interval)')
for name, model in (('scans and scores', 'anchored'), ('scored scans only', 'anchored_scores_only'), ('scans only', 'anchored_scans_only'),
                    ('scans, scores exchanged', 'anchored_shuffled_scores')):
    r = result.reduction(model, 'anchored_without_unpaired').iloc[0]
    print(f'{name:<34} {r.estimate:6.1f}%  ({r.lower:.1f} to {r.upper:.1f})')
