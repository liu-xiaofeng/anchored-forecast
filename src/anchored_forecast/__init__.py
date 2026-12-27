"""Forecast cognition from a brain scan when follow-up is scarce."""
from .cohort import Cohort, Scale, Windows
from .evaluate import Evaluation, calibration_slope, loss_auc, ordering
from .experiment import subsets, vary_followup, vary_unpaired
from .methods import standard_methods
from .model import AnchoredForecast, Settings
from .synthetic import synthetic_cohort

__version__ = '1.0.0'
__all__ = ['AnchoredForecast', 'Settings', 'Cohort', 'Scale', 'Windows', 'Evaluation', 'vary_followup', 'vary_unpaired', 'subsets', 'standard_methods',
           'calibration_slope', 'ordering', 'loss_auc', 'synthetic_cohort']
