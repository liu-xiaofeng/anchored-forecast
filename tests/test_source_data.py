"""The numbers quoted in README.md, looked up in the source data of the article."""
import importlib.util
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec('openpyxl'), 'needs openpyxl')
class SourceData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ['Pooled contrasts', 'Pooled shares', 'Scans or scores, reductions', 'Controls, reductions', 'Uses of the score', 'Score as a reference', 'Errors with the score', 'Uses of the score, tasks', 'Forecast by outcome', 'Score distributions', 'Task shares', 'Assessment timing', 'Loss of points', 'Ordering by training size', 'Ordering, loss of points', 'Groups, error and gains', 'Gain by the score', 'Scores now and later', 'Estimate and both scores']
        cls.sheet = pd.read_excel(ROOT / 'data' / 'Source_Data.xlsx', sheet_name=names)
        cls.readme = (ROOT / 'README.md').read_text(encoding='utf-8')

    def quoted(self, r):
        low, high = (f'{v:.1f}'.replace('-0.0', '0.0').replace('-', '\u2212') for v in (r.reduction_lower, r.reduction_upper))
        text = f'{abs(r.reduction_pct):.1f}% ({low} to {high})'
        self.assertIn(text, self.readme)

    def contrast(self, sheet, model, reference, followed, where='Internal test'):
        t = self.sheet[sheet]
        t = t[(t.evaluation_set == where) & (t.metric == 'mse') & (t.model == model) & (t.reference == reference) & (t.followed == followed)
              & (t.participants == 'everyone') & (t.score_of_person == 'not used')]
        self.assertEqual(len(t), 1)
        return t.iloc[0]

    def test_the_two_gains(self):
        for where in ('Internal test', 'AIBL', 'OASIS-3'):
            self.quoted(self.contrast('Pooled contrasts', 'anchored', 'anchored_without_unpaired', 25, where))
        self.quoted(self.contrast('Pooled contrasts', 'anchored', 'anchored_without_unpaired', 'all'))
        self.quoted(self.contrast('Pooled contrasts', 'anchored', 'cross_sectional', 'all'))
        self.assertAlmostEqual(self.contrast('Pooled contrasts', 'anchored', 'cross_sectional', 25).reduction_pct, -3.6, 1)

    def test_scores_or_scans(self):
        self.quoted(self.contrast('Scans or scores, reductions', 'anchored_scores_only', 'anchored_without_unpaired', 25))
        t = self.sheet['Controls, reductions']
        t = t[(t.model == 'anchored_shuffled_scores') & (t.reference == 'anchored_without_unpaired') & (t.followed == 25)]
        self.assertEqual(len(t), 4)
        self.assertTrue((t.reduction_lower < 0).all())               # no gain is left after the exchange

    def test_known_score(self):
        t = self.sheet['Uses of the score']
        t = t[(t.evaluation_set == 'Internal test') & (t.participants == 'with a score') & (t.followed == 25) & (t.metric == 'mse')].set_index('score_of_person')
        for use in ('not used', 'input', 'input and anchor'):
            self.quoted(t.loc[use])
        r = t.loc['not used minus input']
        self.assertIn(f'{r.reduction_pct:.1f} points ({r.reduction_lower:.1f} to {r.reduction_upper:.1f})', self.readme)
        squared = f"{t.loc['not used'].difference:.2f} and {t.loc['input'].difference:.2f}, a difference of {r.difference:.2f} ({r.difference_lower:.2f} to {r.difference_upper:.2f})"
        self.assertIn(squared, self.readme)

    def test_estimate_and_both_scores(self):
        t = self.sheet['Estimate and both scores']
        t = t[(t.evaluation_set == 'Internal test') & (t.followed.astype(str) == '25')].set_index(['compared_with', 'quantity'])
        for score in ('current score', 'later score'):
            r = t.loc[(score, 'correlation')]
            self.assertIn(f'with the {score} from {r.without_unpaired:.2f} to {r.with_unpaired:.2f}', self.readme)
            self.quoted(t.loc[(score, 'mean squared error')])
        r = t.loc[('later score minus current score', 'mean squared error')]
        self.assertAlmostEqual(r.reduction_pct, t.loc[('later score', 'mean squared error')].reduction_pct - t.loc[('current score', 'mean squared error')].reduction_pct, 3)
        self.assertIn(f'a difference of {r.reduction_pct:.1f} points ({r.reduction_lower:.1f} to {r.reduction_upper:.1f})', self.readme)

    def test_shares_need_a_gain(self):
        t = self.sheet['Task shares']
        self.assertTrue((t.estimate.isna() == (t.full_gain <= 0)).all())

    def test_score_as_a_reference(self):
        t = self.sheet['Score as a reference']
        t = t[(t.evaluation_set == 'Internal test') & (t.followed == 'all') & (t.metric == 'mse')].set_index(['model', 'reference'])
        self.quoted(t.loc[('score_carried_forward', 'anchored')])
        self.quoted(t.loc[('anchored_on_the_score', 'score_carried_forward')])

        t = self.sheet['Errors with the score']
        t = t[(t.evaluation_set == 'Internal test') & (t.followed == 'all') & (t.metric == 'mse')].set_index(['model', 'reference'])
        self.quoted(t.loc[('anchored_score_an_input', 'score_carried_forward')])

    def test_uses_of_the_score_in_the_tasks(self):
        t = self.sheet['Uses of the score, tasks']
        t = t[(t.metric == 'mse') & (t.followed == 25)]
        gain = t[t.quantity == 'unpaired participants added'].pivot(index='task', columns='score_of_person', values='reduction_pct')
        larger = int((gain['not used'] > gain['input and anchor']).sum())
        self.assertIn(f'{larger} of {len(gain)} other tasks', self.readme)
        self.assertIn(f"in {int((gain['not used'] > gain['input']).sum())} of {len(gain)} larger than with the score as an input", self.readme)
        self.assertIn(f"medians {gain['not used'].median():.1f}% and {gain['input and anchor'].median():.1f}%", self.readme)

    def test_share(self):
        t = self.sheet['Pooled shares']
        t = t[(t.evaluation_set == 'Internal test') & (t.participants == 'everyone') & (t.metric == 'mse') & (t.reference == 'anchored')
              & (t.quantity == 'share_of_full_gain') & (t.model == 'cross_sectional_from_unpaired_first')]
        r = t.iloc[0]
        self.assertIn(f'{100 * r.estimate:.0f}% ({100 * r.lower:.0f} to {100 * r.upper:.0f})', self.readme)

    def test_change(self):
        t = self.sheet['Loss of points']
        t = t[(t.evaluation_set == 'Internal test') & (t.loss_points == '3 or more') & (t.followed == 25)]
        area = t.set_index('model').estimate
        self.assertIn(f"from {area['anchored_without_unpaired']:.2f} to {area['anchored']:.2f}", self.readme)
        r = t[t.contrast == 'unpaired participants added'].iloc[0]
        self.assertIn(f'by {r.estimate:.2f} ({r.lower:.2f} to {r.upper:.2f})', self.readme)
        t = self.sheet['Ordering by training size']
        r = t[(t.evaluation_set == 'Internal test') & (t.followed == 'all') & (t.model == 'anchored')].iloc[0]
        self.assertIn(f'{r.estimate:.1f}% ({r.lower:.1f} to {r.upper:.1f}) in the right order', self.readme)
        t = self.sheet['Ordering, loss of points']
        t = t[(t.evaluation_set == 'Internal test') & (t.loss_points == '3 or more')]
        share = t[t.followed == 25].set_index('model').estimate
        self.assertIn(f"from {share['anchored_without_unpaired']:.1f}% to {share['anchored']:.1f}%", self.readme)
        for n in (25, 'all'):
            r = t[(t.followed == n) & (t.contrast == 'unpaired participants added')].iloc[0]
            self.assertIn(f'{r.estimate:.1f} points ({r.lower:.1f} to {r.upper:.1f})'.replace('-', '\u2212'), self.readme)

    def test_groups(self):
        t = self.sheet['Groups, error and gains']
        t = t[(t.contrast == 'unpaired participants added') & (t.followed == 25) & ~t.participants.str.startswith(('All', 'ADNI', 'HABS'))]
        self.assertEqual(len(t), 11)
        self.assertIn(f'by {t.reduction_pct.min():.0f}% to {t.reduction_pct.max():.0f}% in every group', self.readme)
        t = self.sheet['Gain by the score']
        t = t[(t.evaluation_set == 'Internal test') & (t.participants == 'score 29 or 30') & (t.followed == 25) & (t.contrast == 'unpaired participants added')]
        self.assertTrue(len(t) == 1 and t.reduction_upper.iloc[0] < 0)

    def test_small_counts_are_withheld(self):
        for name in ('Forecast by outcome', 'Score distributions', 'Assessment timing', 'Scores now and later'):
            counts = self.sheet[name]['count'].astype(str)
            shown = counts[counts != '<5'].astype(int)
            self.assertTrue(((shown >= 5) | (shown == 0)).all())             # an empty bin is not a small count


if __name__ == '__main__':
    unittest.main()
