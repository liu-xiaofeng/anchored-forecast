"""The anchored forecast with a pretrained tabular Transformer (TabPFN version 2) in place of the regressions.

One copy of the network is conditioned on the pairs and gives a supervised forecast. Another is conditioned on the
visits with a same-visit score and gives the anchor. The correction and its nested weight are computed as before.
Nothing is tuned.

    from anchored_forecast import AnchoredForecast
    from anchored_forecast.transformer import TransformerStage
    model = AnchoredForecast(stage=lambda: TransformerStage('tabpfn-v2-regressor.ckpt', device='cuda')).fit(cohort)

Needs `pip install ".[transformer]"` and the published weights of version 2 (tabpfn-v2-regressor.ckpt, from the model page of
TabPFN-v2-reg on Hugging Face). Later releases of the tabpfn package read them as well.
"""
import numpy as np

from .model import SOURCES


class TransformerStage:
    """First stage with two columns: the supervised forecast and the anchor."""

    def __init__(self, weights, device='auto', estimators=4):
        self.options = dict(model_path=weights, device=device, n_estimators=estimators, random_state=0)

    def layout(self, cohort):
        return 1, 1

    def _network(self, x, y):
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(**self.options).fit(x.astype('float32'), y)

    def fit(self, cohort, pairs, sources, shuffled, seed):
        self.sources = tuple(sources)
        rows = cohort.pair_scan[pairs]
        self.supervised = self._network(cohort.x[rows], cohort.pair_score[pairs])
        followed = np.flatnonzero(np.isin(cohort.person, cohort.person[rows]))
        everyone = np.r_[followed, np.flatnonzero(cohort.unpaired)]
        self.current = {}
        for kind in {SOURCES[k][1] for k in self.sources}:
            values = shuffled if kind == 'shuffled' else cohort.score
            pool = followed if kind == 'followed' else everyone
            pool = pool[np.isfinite(values[pool])]
            enough = len(np.unique(cohort.person[pool])) >= 5
            self.current[kind] = self._network(cohort.x[pool], values[pool]) if enough else None
        return self

    def inputs(self, cohort, rows):
        x = cohort.x[rows].astype('float32')
        supervised = self.supervised.predict(x)
        current = {k: np.zeros(len(x)) if m is None else m.predict(x) for k, m in self.current.items()}
        return {k: np.column_stack([supervised, current[SOURCES[k][1]]]).astype(float) for k in self.sources}
