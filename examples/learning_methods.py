"""The gain from unpaired participants with other ways of learning from the same records.

    python examples/learning_methods.py

Four standard methods on two made-up cohorts with 25 followed participants in training. Each method is compared with
itself after the unpaired participants were removed. Under a minute on 8 cores.
"""
from anchored_forecast import Cohort, Evaluation, standard_methods, synthetic_cohort, vary_followup

BLOCKS = ('uptake_', 'volume_')

train = Cohort.from_tables(*synthetic_cohort(1600, seed=1), blocks=BLOCKS)
test = Cohort.from_tables(*synthetic_cohort(800, seed=2), blocks=BLOCKS)
table = vary_followup(train, test, sizes=[25], repeats=8, everyone=False, fit=standard_methods)
result = Evaluation(table)
error = result.errors().set_index('model').estimate

print('Method               without unpaired   with unpaired   error reduced by (95% interval)')
for m in ('pseudo_labels', 'surrogate_labels', 'pretraining', 'multitask'):
    r = result.reduction(m, m + '_without_unpaired').iloc[0]
    print(f"{m:<20} {error[m + '_without_unpaired']:16.2f} {error[m]:15.2f}   {r.estimate:6.1f}%  ({r.lower:.1f} to {r.upper:.1f})")
