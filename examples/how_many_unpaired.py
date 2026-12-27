"""The gain by the number of unpaired participants.

    python examples/how_many_unpaired.py

Two made-up cohorts. With 25 followed participants in training, the number of unpaired participants is varied. The error
is compared with that of the anchored forecast without unpaired participants. About a minute on 8 cores.
"""
from anchored_forecast import Cohort, Evaluation, synthetic_cohort, vary_unpaired

BLOCKS = ('uptake_', 'volume_')
SIZES = (25, 100, 400)

train = Cohort.from_tables(*synthetic_cohort(1600, seed=1), blocks=BLOCKS)
test = Cohort.from_tables(*synthetic_cohort(800, seed=2), blocks=BLOCKS)
result = Evaluation(vary_unpaired(train, test, followed=25, sizes=SIZES, repeats=8), resample_subsets=True)
error = result.errors().set_index('model').estimate

print('Unpaired participants    error   reduced by (95% interval)')
print(f"{'none':<24} {error['unpaired_0']:5.2f}")
for m in (*SIZES, 'all'):
    r = result.reduction(f'unpaired_{m}', 'unpaired_0').iloc[0]
    print(f"{m:<24} {error[f'unpaired_{m}']:5.2f}   {r.estimate:5.1f}%  ({r.lower:.1f} to {r.upper:.1f})")
