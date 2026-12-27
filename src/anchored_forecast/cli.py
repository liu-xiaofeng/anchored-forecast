"""Command line.

    anchored-forecast demo
    anchored-forecast curve scans.csv assessments.csv --blocks uptake_ volume_
    anchored-forecast predict scans.csv assessments.csv new_scans.csv --out forecasts.csv
"""
import argparse

import numpy as np
import pandas as pd

from .cohort import Cohort, Scale
from .evaluate import Evaluation
from .experiment import vary_followup
from .model import AnchoredForecast, Settings
from .synthetic import synthetic_cohort

BLOCKS = ('uptake_', 'volume_')
COLUMNS = ('supervised', 'anchored_without_unpaired', 'anchored')


def report(table, metric='mse', samples=2000, start='cross_sectional'):
    """The two gains at every number of followed participants, as text.

    `start` is the forecast that the correction is added to: the cross-sectional model, or score_carried_forward if the
    forecast starts from the same-visit score of the person (from the cross-sectional model where there is none).
    """
    e = Evaluation(table, metric, samples)
    errors = e.errors().pivot(index='followed', columns='model', values='estimate')
    unpaired = e.reduction('anchored', 'anchored_without_unpaired').set_index('followed')
    followup = e.reduction('anchored', start).set_index('followed')
    top, below = ('cross-', 'sectional') if start == 'cross_sectional' else ('current', 'score')
    cell = lambda r: f'{r.estimate:6.1f}% ({r.lower:.1f} to {r.upper:.1f})'
    lines = [f'{len(e.people):,} test participants, {dict(mse="mean squared error", mae="mean absolute error")[metric]}', '',
             f"{'':>9} {'':>9} {'anchored,':>9} {'':>9} {'':>9}   {'error lowered by (95% interval)'}",
             f"{'people':>9} {'pairs':>9} {'without':>9} {'':>9} {top:>9}   {'unpaired':<25} {''}",
             f"{'followed':>9} {'only':>9} {'unpaired':>9} {'anchored':>9} {below:>9}   {'participants':<25} {'correction'}"]
    for n in e.sizes:
        x = errors.loc[n]
        lines.append(f'{n:>9,} ' + ' '.join(f'{x[c]:9.2f}' for c in COLUMNS + (start,)) + f'   {cell(unpaired.loc[n]):<25} {cell(followup.loc[n])}')
    if start != 'cross_sectional':
        return '\n'.join(lines)
    share = e.share_without_followup()
    lines += ['', f"Trained on same-visit scores alone, the cross-sectional model reaches {100 * share['estimate']:.0f}% of the gain over the "
              f"training mean that all follow-up gives ({100 * share['lower']:.0f} to {100 * share['upper']:.0f}%)."]
    return '\n'.join(lines)


def demo(a):
    train, test = (Cohort.from_tables(*synthetic_cohort(n, seed=s), blocks=BLOCKS) for n, s in ((a.people, 1), (a.people // 2, 2)))
    s = train.summary()
    print(f"Synthetic cohort: {s['followed']:,} followed and {s['unpaired']:,} unpaired training participants, {s['pairs']:,} pairs.\n")
    sizes = [n for n in (25, 100, 400) if n < s['followed']]
    print(report(vary_followup(train, test, sizes=sizes, repeats=a.repeats, jobs=a.jobs)))


def _settings(a):
    return Settings(impairment_inputs=a.impairment_inputs)


def _cohort(a, scans):
    scale = Scale(a.low, a.high, a.low if a.worse_if_high else a.high)
    return Cohort.from_tables(scans, pd.read_csv(a.assessments), blocks=a.blocks, covariates=a.covariates, scale=scale)


def curve(a):
    """Hold out people at random, train on the others."""
    cohort = _cohort(a, pd.read_csv(a.scans))
    people = np.random.default_rng(a.seed).permutation(np.unique(cohort.person))
    test = np.isin(cohort.person, people[:round(a.test_share * len(people))])
    train, test = cohort.rows(~test), cohort.rows(test)
    print(', '.join(f"{v:,} {k.replace('_', ' ')}" for k, v in train.summary().items()), '\n')
    table = vary_followup(train, test, sizes=a.sizes, repeats=a.repeats, use_score=a.use_score, settings=_settings(a), jobs=a.jobs)
    if a.out:
        table.to_csv(a.out, index=False)
    for metric in ('mse', 'mae'):
        print(report(table, metric, start='score_carried_forward' if a.use_score == 'anchor' else 'cross_sectional'), '\n')


def predict(a):
    train = _cohort(a, pd.read_csv(a.scans))
    model = AnchoredForecast(use_score=a.use_score, settings=_settings(a)).fit(train)
    table = pd.read_csv(a.new_scans)
    known = pd.read_csv(a.assessments) if a.use_score != 'ignore' else pd.DataFrame(dict(person=[], date=[], score=[]))
    scale = train.scale
    new = Cohort.from_tables(table, known, blocks=a.blocks, covariates=a.covariates, scale=scale)
    out = model.parts(new)
    print(f"Fitted to {len(train.pair_scan):,} pairs of {len(train.followed_people):,} people. Weight of the correction: {model.weight['all']:.2f}")
    out.to_csv(a.out, index=False, float_format='%.3f')
    print(f'{len(out):,} forecasts written to {a.out}')


def main(argv=None):
    top = argparse.ArgumentParser(prog='anchored-forecast', description='Forecast cognition from a brain scan when follow-up is scarce.')
    sub = top.add_subparsers(required=True, metavar='command')
    d = sub.add_parser('demo', help='vary follow-up in a made-up cohort')
    d.add_argument('--people', type=int, default=1600)
    d.add_argument('--repeats', type=int, default=4)
    d.set_defaults(run=demo)
    c = sub.add_parser('curve', help='what unpaired participants and the correction add in your cohort')
    p = sub.add_parser('predict', help='fit the anchored forecast and apply it to new scans')
    for s in (c, p):
        s.add_argument('scans', help='table with columns scan, person, date and the measurements')
        s.add_argument('assessments', help='table with columns person, date, score')
        s.add_argument('--blocks', nargs='+', help='prefixes of the names of the measurements, one for each nested block')
        s.add_argument('--covariates', nargs='+', default=[], help='columns of the scan table such as age')
        s.add_argument('--low', type=float, default=0., help='lowest score of the scale')
        s.add_argument('--high', type=float, default=30., help='highest score of the scale')
        s.add_argument('--worse-if-high', action='store_true', help='high scores mean impairment')
        s.add_argument('--impairment-inputs', action='store_true', help='two more inputs for scales on which many people have the best score, as used in the article for the CDR sum of boxes')
        s.add_argument('--use-score', choices=('ignore', 'input', 'anchor'), default='ignore', help='use of the same-visit score of the person to be forecast')
    c.add_argument('--sizes', type=int, nargs='+', default=[25, 50, 100, 200, 400, 800])
    c.add_argument('--repeats', type=int, default=20)
    c.add_argument('--test-share', type=float, default=.3)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--out', help='file for the forecast of every test pair')
    c.set_defaults(run=curve)
    p.add_argument('new_scans', help='table of the scans to forecast, in the format of the first table')
    p.add_argument('--out', default='forecasts.csv')
    p.set_defaults(run=predict)
    for s in (d, c):
        s.add_argument('--jobs', type=int, help='processes to use')
    a = top.parse_args(argv)
    a.run(a)


if __name__ == '__main__':
    main()
