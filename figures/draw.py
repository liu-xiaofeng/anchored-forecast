"""The results of the article, drawn from data/Source_Data.xlsx.

    python figures/draw.py                            every figure, about a minute
    python figures/draw.py two_gains current_score    some of them

Files go to figures/out. Panels may be arranged differently in the article. The schematic of the method is in docs, and
distributions with counts that the workbook withholds are not drawn here.

Color and marker follow what a model was trained on: blue squares, pairs only; crimson circles, anchored forecast;
orange diamonds, cross-sectional model; lavender triangles, direct regression on the inputs of the anchored forecast;
gray, references. A gain takes the color of what was added: orange, unpaired participants; blue, the correction
learned from follow-up. Conditions of one gain that are compared with each other have their own color and marker.
A tint of a color is a 95% interval, or the range named in the legend.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from style import (Canvas, Frame, W, INK, INK2, INK3, RULE, GRID, BAND, BLUE, BLUE_M, BLUE_L, ROSE, ROSE_M, ROSE_L,
                      ORANGE, ORANGE_M, ORANGE_L, LAV, LAV_M, LAV_L, TEAL, SLATE, GRAY, GRAY_M, GRAY_L, GRAY_D, DARK,
                      FOLLOW, FS, SMALL, TINY, num, count, ramp, width)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'Source_Data.xlsx'
OUT = Path(__file__).resolve().parent / 'out'
NAMES = {'cv': 'Cross-validation', 'test': 'Internal test', 'AIBL': 'AIBL', 'OASIS': 'OASIS-3',
         'test:ADNI': 'Internal test, ADNI', 'test:HABS_HD': 'Internal test, HABS-HD'}
TITLES = {'cv': 'Cross-validation', 'test': 'Internal test', 'AIBL': 'AIBL', 'OASIS': 'OASIS-3'}
SIZES = [25, 50, 100, 200, 400, 800]
ANCH, ANCH0, SUP, CS = 'anchored', 'anchored_without_unpaired', 'supervised', 'cross_sectional'


# ------------------------------------------------------------------------------------------- data
@lru_cache(maxsize=None)
def tab(name):
    """One sheet of the workbook. The number of followed participants is 0 where it says "all", and -1 where nothing was trained."""
    t = pd.read_excel(DATA, sheet_name=name)
    if 'followed' in t:
        t['followed'] = [0 if n == 'all' else -1 if pd.isna(n) else int(n) for n in t.followed]
    return t


@lru_cache(maxsize=None)
def scores(file='Pooled scores'):
    return tab(file).set_index(['evaluation_set', 'participants', 'score_of_person', 'metric', 'model', 'followed']).sort_index()


@lru_cache(maxsize=None)
def contrasts(file='Pooled contrasts'):
    return tab(file).set_index(['evaluation_set', 'participants', 'score_of_person', 'metric', 'model', 'reference', 'followed']).sort_index()


def one(r):
    if isinstance(r, pd.Series):
        return r
    assert len(r) == 1
    return r.iloc[0]


def S(sample, model, n=0, use='not used', metric='mse', people='everyone'):
    """Error of a model. use: use of the person's own score. people: everyone, or those with a score."""
    return one(scores().loc[(NAMES[sample], people, use, metric, model, n)])


def C(sample, model, ref, n=0, use='not used', metric='mse', people='everyone'):
    """Reduction in error of a model relative to a reference trained on the same number of followed participants."""
    return one(contrasts().loc[(NAMES[sample], people, use, metric, model, ref, n)])


def curve(sample, model, **kw):
    """Scores along the number of followed participants; the fit to all pairs comes last."""
    return pd.DataFrame([S(sample, model, n, **kw) for n in SIZES + [0]]).reset_index(drop=True)


def ccurve(sample, model, ref, **kw):
    return pd.DataFrame([C(sample, model, ref, n, **kw) for n in SIZES + [0]]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------- learning curves
def positions(x0, x1, sizes=SIZES, gap=20):
    """Canvas x of each training size on a log axis, and of the fit to all pairs after a gap."""
    a, b = x0 + 7, x1 - gap - 5
    px = a + (np.log(sizes) - np.log(sizes[0])) / (np.log(sizes[-1]) - np.log(sizes[0])) * (b - a)
    return np.r_[px, x1 - 5]


def apart(px, dx):
    """Shift only the fit to all pairs, where the models would hide one another."""
    return np.r_[px[:-1], px[-1] + dx]


def size_axis(c, px, y, sizes=SIZES, title='Followed participants', every=1, full='all', half=5):
    c.line(px[0] - 5, y, px[-2] + 5, y, INK2, 0.6)
    c.line(px[-1] - half, y, px[-1] + half, y, INK2, 0.6)
    for i, (x, n) in enumerate(zip(px, list(sizes) + [full])):
        c.line(x, y, x, y + 2.4, INK2, 0.6)
        if n == full or i % every == 0:
            c.text(x, y + 7.4, str(n), SMALL, INK2, ha='center')
    if title:
        c.text((px[0] + px[-1]) / 2, y + 16.6, title, FS, INK, ha='center')


def line(c, f, px, v, color, shape, size=4.2, fc=None, ec='white', lw=1.15, ls='-', band=None, z=4, ew=0.6, ci=None, dx=0.0):
    """One series over training sizes; the last point (all pairs) is not joined to the others.

    band: range over training subsets. ci: interval, which the last point has as well. dx moves the last point only.
    """
    px, py = apart(px, dx), f.y(f.clip(v))
    if band is not None or ci is not None:
        lo, hi = (f.y(f.clip(k)) for k in (band if ci is None else ci))
        c.fill(np.r_[px[:-1], px[-2::-1]], np.r_[lo[:-1], hi[-2::-1]], color, 0.16, 1)
    if ci is not None:
        c.interval(px[-1], lo[-1], px[-1], hi[-1], color)
    if lw:
        c.path(px[:-1], py[:-1], color, lw, z, ls=ls)
    if shape:
        for x, y in zip(px, py):
            c.mark(x, y, shape, color if fc is None else fc, ec, size, ew, z + 1)


def beyond(c, f, x, value, color):
    """The end of a range that lies above the axis, written where the band is cut."""
    c.arrow(x, f.y0 + 1, x, f.y0 - 7, color, 0.8, 4.0, z=6)
    c.text(x + 4.5, f.y0 - 4.4, f'to {num(value, 1)}', TINY, INK2)


def learning(c, x0, x1, y0, y1, sample, ylim, ticks, metric='mse', simple=True, same=True, ylabel=None,
             title=True, digits=0, every=1, axis_title='Followed participants'):
    """Error against the number of followed participants for the three forecasts and their controls."""
    f = Frame(c, x0, x1, y0, y1, (0, 1), ylim)
    px = positions(x0, x1)
    f.yaxis(ticks, digits=digits)
    if ylabel:
        c.text(x0 - 21, (y0 + y1) / 2, ylabel, FS, INK, ha='center', rotation=90)
    get = lambda m: curve(sample, m, metric=metric)
    mean, sup, cs, anc = get('training_mean'), get(SUP), get(CS), get(ANCH)
    c.path(px[:-1], f.y(f.clip(mean.estimate))[:-1], GRAY, 0.9, 2, ls=(0, (1.2, 1.8)))
    c.path(px[-1] + np.array([-4, 4]), np.repeat(f.y(f.clip(mean.estimate))[-1:], 2), GRAY, 0.9, 2, ls=(0, (1.2, 1.8)))
    if simple:
        line(c, f, apart(px, -4.2), get('plain_average').estimate, BLUE_M, 's', 3.4, 'white', BLUE_M, 0.9, ew=0.8, z=3)
    line(c, f, apart(px, 1.4), sup.estimate, BLUE, 's', 4.0, band=(sup.subset_min, sup.subset_max))
    if same:
        line(c, f, apart(px, -1.4), get(ANCH0).estimate, ROSE_M, 'o', 3.6, 'white', ROSE, 0.9, ew=0.8, z=3)
    line(c, f, px, cs.estimate, ORANGE, 'D', 3.8, ls=(0, (3.2, 1.6)), z=5)
    line(c, f, apart(px, 4.2), anc.estimate, ROSE, 'o', 4.4, band=(anc.subset_min, anc.subset_max), z=6)
    size_axis(c, px, y1, title=axis_title, every=every)
    if title == 'stack':
        c.text(x0 + 2, y0 - 13.4, TITLES[sample], SMALL, INK, True)
        c.text(x0 + 2, y0 - 6, f'{count(sup.people.iloc[0])} people', TINY, INK2)
    elif title:
        c.text(x0 + 2, y0 - 6, TITLES[sample], SMALL, INK, True)
        c.text(x1, y0 - 6, f'{count(sup.people.iloc[0])} people', TINY, INK2, ha='right')
    return f, px


# ---------------------------------------------------------------------------------------------- gains
UNPAIRED = dict(new=ANCH, ref=ANCH0, color=ORANGE, shape='D', size=4.2)          # what unpaired participants add
FOLLOWUP = dict(new=ANCH, ref=CS, color=BLUE, shape='s', size=4.2)             # what the correction learned from follow-up adds


def gains(c, x0, x1, y0, y1, sample, ylim, ticks, labels=True, ylabel=None, every=1, subsets=False, axis_title='Followed participants',
          title=None):
    """The two gains by the number of followed participants, with intervals and optionally every training subset."""
    f = Frame(c, x0, x1, y0, y1, (0, 1), ylim)
    px = positions(x0, x1, gap=16)
    f.yaxis(list(ticks), zero=0, suffix='%', labels=labels)
    if ylabel:
        c.text(x0 - 25, (y0 + y1) / 2, ylabel, FS, INK, ha='center', rotation=90)
    if subsets:
        d = tab('Gain by training subset')
        rng = np.random.default_rng(3)
        for name, g, dx in (('unpaired participants added', UNPAIRED, -2.6), ('correction added', FOLLOWUP, 2.6)):
            for x, n in zip(px, SIZES):
                v = d[(d.contrast == name) & (d.followed == n)].reduction.to_numpy()
                for a, b in zip(x + dx + np.sign(dx) * rng.uniform(1.6, 4.6, len(v)), f.y(f.clip(v))):
                    c.ax.plot([a], [b], 'o', ms=1.7, mfc=g['color'], mec='none', alpha=0.45, zorder=2.5)
    out = {}
    for g, dx in ((FOLLOWUP, 2.6), (UNPAIRED, -2.6)):
        t = ccurve(sample, g['new'], g['ref'])
        line(c, f, px, t.reduction_pct, g['color'], g['shape'], g['size'], ci=(t.reduction_lower, t.reduction_upper), z=6, dx=dx)
        out[g['shape']] = t
    size_axis(c, px, y1, title=axis_title, every=every)
    if title:
        c.text(x0 + 2, y0 - 13.4, title, SMALL, INK, True)
        c.text(x0 + 2, y0 - 6, f"{count(S(sample, 'training_mean').people)} people", TINY, INK2)
    return f, px, out


def models_key(c, x, y, step=9.4, simple=True):
    """Legend of the learning curves in two columns."""
    c.key(x, y, 'Anchored', 'o', ROSE, line=ROSE)
    c.key(x, y + step, 'Anchored without unpaired', 'o', 'white', ROSE, 3.6, 0.8, line=ROSE_M, lw=0.9)
    c.key(x, y + 2 * step, 'Cross-sectional', 'D', ORANGE, size=3.8, line=ORANGE, ls=(0, (3.2, 1.6)))
    x += 112
    c.key(x, y, 'Supervised', 's', BLUE, size=4.0, line=BLUE)
    if simple:
        c.key(x, y + step, 'Supervised, plain average', 's', 'white', BLUE_M, 3.4, 0.8, line=BLUE_M, lw=0.9)
    c.ax.plot([x - 6, x + 6], [y + 2 * step] * 2, color=GRAY, lw=0.9, ls=(0, (1.2, 1.8)), zorder=3)
    c.text(x + 9, y + 2 * step, 'Training mean', SMALL, INK2)
    c.swatch(x, y + 3 * step, (ROSE, BLUE), 'Range over training subsets')


def models_row(c, x, y):
    """The same legend on one line."""
    x = c.key(x, y, 'Anchored', 'o', ROSE, line=ROSE) + 11
    x = c.key(x, y, 'Anchored without unpaired', 'o', 'white', ROSE, 3.6, 0.8, line=ROSE_M, lw=0.9) + 11
    x = c.key(x, y, 'Supervised', 's', BLUE, size=4.0, line=BLUE) + 11
    x = c.key(x, y, 'Supervised, plain average', 's', 'white', BLUE_M, 3.4, 0.8, line=BLUE_M, lw=0.9) + 11
    x = c.key(x, y, 'Cross-sectional', 'D', ORANGE, size=3.8, line=ORANGE, ls=(0, (3.2, 1.6))) + 11
    c.ax.plot([x - 6, x + 6], [y, y], color=GRAY, lw=0.9, ls=(0, (1.2, 1.8)), zorder=3)
    x += 9 + width('Training mean', SMALL) + 11
    c.text(x - 11 - width('Training mean', SMALL), y, 'Training mean', SMALL, INK2)
    c.swatch(x, y, (ROSE, BLUE), 'Range over training subsets')


# ============================================================================================ the two forecasts against the outcome
DEEP = {ORANGE: '#A64B00', ROSE: '#6F1529', BLUE: '#27477A', GRAY_D: INK}


def share(sample, model, metric='mse'):
    t = tab('Pooled shares')
    t = t[(t.evaluation_set == NAMES[sample]) & (t.participants == 'everyone') & (t.metric == metric) & (t.model == model)
          & (t.reference == ANCH) & (t.quantity == 'share_of_full_gain')]
    assert len(t) == 1
    return t.iloc[0]


FEW = 5          # smaller groups of participants are shown as one class


def shade(count, most):
    """Position on the color scale. Cells of 1 to 4 people share the lightest color."""
    return 0.06 if count < FEW else 0.20 + 0.80 * np.log(count / FEW) / np.log(most / FEW)


def by_forecast(sample, model):
    """Counts of participants by forecast and observed MMSE, and by each of the two."""
    t = tab('Forecast by outcome')
    t = t[(t.evaluation_set == NAMES[sample]) & (t.model == model)]
    inside = t.forecast.ne('all') & t.observed.ne('all')
    return t[inside].set_index(['forecast', 'observed'])['count'], *(t[t[b].eq('all')].set_index(a)['count'] for a, b in (('forecast', 'observed'), ('observed', 'forecast')))


def jointplot(c, x0, y0, side, counts, color, light, xlabel, ylabel=None, lo=17, hi=30):
    """Counts of participants by two scores, with their marginal distributions. Scores below lo share a first column and a bottom row."""
    number = lambda n: FEW / 2 if n == '<5' else int(n)
    score = lambda v: lo - 1 if v == f'<{lo}' else int(v)
    cells, a, b = ({k if isinstance(k, tuple) else (k,): number(n) for k, n in s.items()} for s in counts)
    gap = 2.4
    cell = (side - gap) / (hi - lo + 2)
    left = lambda v: x0 if v < lo else x0 + cell + gap + (v - lo) * cell
    top = lambda v: y0 + side - cell if v < lo else y0 + (hi - v) * cell
    cmap = ramp('c', [light, color, DEEP[color]])
    most = int(max(cells.values()))
    c.rect(x0 + cell + gap, y0, side - cell - gap, side - cell - gap, fc=BAND, z=0)
    c.rect(x0, y0, cell, side - cell - gap, fc=BAND, z=0)
    c.rect(x0 + cell + gap, y0 + side - cell, side - cell - gap, cell, fc=BAND, z=0)
    c.rect(x0, y0 + side - cell, cell, cell, fc=BAND, z=0)
    for (u, v), n in cells.items():
        c.rect(left(score(u)) + .3, top(score(v)) + .3, cell - .6, cell - .6, fc=cmap(shade(n, most)), r=0.7, z=2)
    c.path([x0 + cell + gap, x0 + side], [y0 + side - cell - gap, y0], INK2, 0.6, z=3, ls=(0, (2.6, 2.0)))
    ticks = [(lo - 1, '<' + str(lo)), (18, '18'), (22, '22'), (26, '26'), (30, '30')]
    c.line(x0, y0 + side, x0 + side, y0 + side, INK2, 0.6)
    c.line(x0, y0, x0, y0 + side, INK2, 0.6)
    for v, name in ticks:
        x, y = left(v) + cell / 2, top(v) + cell / 2
        c.line(x, y0 + side, x, y0 + side + 2.4, INK2, 0.6)
        c.text(x, y0 + side + 7.4, name, SMALL, INK2, ha='center')
        c.line(x0 - 2.4, y, x0, y, INK2, 0.6)
        c.text(x0 - 4.4, y, name, SMALL, INK2, ha='right')
    c.text(x0 + side / 2, y0 + side + 16.6, xlabel, FS, INK, ha='center')
    if ylabel:
        c.text(x0 - 21, y0 + side / 2, ylabel, FS, INK, ha='center', rotation=90)
    mh = 15
    for (v,), n in a.items():
        h = mh * n / max(a.values())
        c.rect(left(score(v)) + .5, y0 - 2.5 - h, cell - 1.0, h, fc=color, r=0.6, z=2, alpha=0.75)
    for (v,), n in b.items():
        c.rect(x0 + side + 2.5, top(score(v)) + .5, mh * n / max(b.values()), cell - 1.0, fc=GRAY_M, r=0.6, z=2)
    x = x0 + 1
    for v, name in ((1, '1\u20134'), (FEW, str(FEW)), (20, '20'), (most, str(most))):
        c.rect(x, y0 - 14.6, 5.2, 5.2, fc=cmap(shade(v, most)), r=0.7, z=4)
        c.text(x + 7, y0 - 12, name, TINY, INK2)
        x += 7 + width(name, TINY) + 5
    c.text(x - 2, y0 - 12, 'people', TINY, INK2)


def no_followup():
    c = Canvas(336)
    # ---------------------------------------------------------------- a, b: forecast against outcome
    side, y0 = 132, 38
    c.panel('a', 2, 10, 'Cross-sectional model', 'same-visit scores alone')
    c.panel('b', 186, 10, 'Anchored forecast', 'all followed')
    for x0, model, color, light, ylabel in ((30, CS, ORANGE, ORANGE_L, 'Observed MMSE two years later'), (214, ANCH, ROSE, ROSE_L, None)):
        jointplot(c, x0, y0, side, by_forecast('test', model), color, light, 'Forecast MMSE', ylabel)
        mse, mae = S('test', model), S('test', model, metric='mae')
        c.text(x0 + 16, y0 + 9, f'MSE {num(mse.estimate)}', SMALL, INK, True)
        c.text(x0 + 16, y0 + 18, f'MAE {num(mae.estimate)}', SMALL, INK2)
    # ---------------------------------------------------------------- c: calibration
    c.panel('c', 372, 10, 'Calibration', 'internal test')
    cal = tab('Calibration')
    cal = cal[cal.evaluation_set.eq('Internal test')]
    f = Frame(c, 398, W - 6, y0, y0 + side, (23.2, 30.2), (21, 30.6))
    f.yaxis([22, 24, 26, 28, 30], grid=True)
    f.xaxis([24, 26, 28, 30], title='Mean forecast MMSE')
    c.text(398 - 19, y0 + side / 2, 'Mean observed MMSE', FS, INK, ha='center', rotation=90)
    c.path([float(f.x(23.2)), float(f.x(30.2))], [float(f.y(23.2)), float(f.y(30.2))], INK2, 0.6, z=2, ls=(0, (2.6, 2.0)))
    for model, color, shape, size in ((CS, ORANGE, 'D', 4.0), (ANCH, ROSE, 'o', 4.4)):
        b = cal[(cal.model == model) & (cal.quantity == 'bin')].sort_values('forecast')
        f.band(b.forecast, b.lower, b.upper, color)
        f.series(b.forecast, b.observed, color, 1.0, shape, size=size)
    for i, (model, color, shape, name) in enumerate(((CS, ORANGE, 'D', 'Cross-sectional'), (ANCH, ROSE, 'o', 'Anchored'))):
        sl = cal[(cal.model == model) & (cal.quantity == 'slope')].iloc[0]
        y = y0 - 13.5 + i * 8.6
        c.mark(402, y, shape, color, 'white', 4.2)
        c.text(408, y, f'{name}, slope {num(sl.observed)}', SMALL, INK2)
    # ---------------------------------------------------------------- d: error in four samples
    dy = 206
    c.panel('d', 2, dy + 6, 'Error of the two forecasts')
    rows = [('test', 'Internal test'), ('cv', 'Cross-validation'), ('AIBL', 'AIBL'), ('OASIS', 'OASIS-3')]
    for j, (metric, title, lim, ticks, digits) in enumerate((('mse', 'Mean squared error', (3.4, 20), [4, 8, 12, 16, 20], 0),
                                                             ('mae', 'Mean absolute error', (1.3, 2.8), [1.4, 1.8, 2.2, 2.6], 1))):
        fx0 = 84 + j * 124
        f = Frame(c, fx0, fx0 + 104, dy + 20, dy + 94, lim, (0, 1))
        for t in ticks:
            c.line(float(f.x(t)), dy + 20, float(f.x(t)), dy + 94, GRID, 0.5, z=1)
        c.line(fx0, dy + 94, fx0 + 104, dy + 94, INK2, 0.6)
        for t in ticks:
            c.line(float(f.x(t)), dy + 94, float(f.x(t)), dy + 96.4, INK2, 0.6)
            c.text(float(f.x(t)), dy + 101.4, num(t, digits), SMALL, INK2, ha='center')
        c.text(fx0 + 52, dy + 111, title + (', points squared' if metric == 'mse' else ', points'), FS, INK, ha='center')
        for i, (sample, label) in enumerate(rows):
            y = dy + 29 + i * 18.4
            m, z, a = S(sample, 'training_mean', metric=metric), S(sample, CS, metric=metric), S(sample, ANCH, metric=metric)
            if j == 0:
                c.text(8, y - 3.4, label, SMALL, INK, True)
                c.text(8, y + 4.2, f'{count(m.people)} people', TINY, INK2)
            c.line(float(f.x(m.estimate)), y - 5, float(f.x(m.estimate)), y + 5, GRAY_D, 1.5, z=3.5)
            f.hbar(z.estimate, z.lower, z.upper, y - 2.7, ORANGE, 'D', 4.2)
            f.hbar(a.estimate, a.lower, a.upper, y + 2.7, ROSE, 'o', 4.6)
    ky = dy + 124
    c.line(10, ky - 4, 10, ky + 4, GRAY_D, 1.5)
    c.text(15, ky, 'Training mean', SMALL, INK2)
    c.key(76, ky, 'Cross-sectional', 'D', ORANGE, size=4.2)
    c.key(146, ky, 'Anchored, all followed', 'o', ROSE)
    # ---------------------------------------------------------------- e: where the supervision comes from
    ex = 344
    c.panel('e', ex, dy + 6, 'Source of cross-sectional supervision')
    sup = tab('Cross-sectional sources')
    sup = sup[sup.evaluation_set.eq('Training')].set_index('source')
    src = [('all', 'All visits'), ('followed', 'Followed participants'), ('first', 'First visit of everyone'),
           ('unpaired_first', 'Unpaired, first visit')]
    f = Frame(c, ex + 86, W - 12, dy + 20, dy + 94, (0.35, 1.0), (0, 1))
    for t in (0.4, 0.6, 0.8, 1.0):
        c.line(float(f.x(t)), dy + 20, float(f.x(t)), dy + 94, INK2 if t == 1.0 else GRID, 0.6 if t == 1.0 else 0.5, z=1)
        c.line(float(f.x(t)), dy + 94, float(f.x(t)), dy + 96.4, INK2, 0.6)
        c.text(float(f.x(t)), dy + 101.4, f'{int(100 * t)}%', SMALL, INK2, ha='center')
    c.line(ex + 86, dy + 94, W - 12, dy + 94, INK2, 0.6)
    c.text((ex + 86 + W - 12) / 2, dy + 111, 'Share of the gain of all follow-up', FS, INK, ha='center')
    for i, (key, label) in enumerate(src):
        y = dy + 29 + i * 18.4
        c.text(ex + 4, y - 3.4, label, SMALL, INK, True)
        c.text(ex + 4, y + 4.2, f"{count(sup.loc[key, 'people'])} people, {count(sup.loc[key, 'visits'])} visits", TINY, INK2)
        a, b = share('test', 'cross_sectional_from_' + key), share('cv', 'cross_sectional_from_' + key)
        f.hbar(a.estimate, a.lower, a.upper, y - 2.7, ORANGE, 'D', 4.2)
        f.hbar(b.estimate, b.lower, b.upper, y + 2.7, SLATE, 'o', 4.2)
        c.text(float(f.x(0.47)), y - 3.3, f'{round(100 * a.estimate)}%', SMALL, INK, True, ha='center')
        c.text(float(f.x(0.47)), y + 3.7, f'{round(100 * b.estimate)}%', TINY, INK2, ha='center')
    c.key(ex + 60, ky, 'Internal test', 'D', ORANGE, size=4.2)
    c.key(ex + 112, ky, 'Cross-validation', 'o', SLATE, size=4.2)
    c.save('no_followup', OUT)


# ============================================================================================ the two gains
def two_gains():
    c = Canvas(493)
    y0, y1 = 24, 152
    c.panel('a', 2, 10, 'Error by the amount of follow-up', 'internal test')
    f, px = learning(c, 30, 250, y0, y1, 'test', (7.4, 12.6), [8, 9, 10, 11, 12], ylabel='Mean squared error', title=None,
                     axis_title='Followed participants')
    beyond(c, f, px[0], curve('test', SUP).subset_max.iloc[0], BLUE)
    models_key(c, 38, y1 + 30)
    c.panel('b', 276, 10, 'The two gains', 'internal test, 20 subsets')
    f, px, t = gains(c, 308, W - 4, y0, y1, 'test', (-26, 34), (-20, -10, 0, 10, 20, 30), ylabel='Reduction in MSE', subsets=True)
    a, b = t['D'], t['s']
    c.text(px[0] + 8, float(f.y(a.reduction_upper[0])) - 3.4, f'{num(a.reduction_pct[0], 1)}%', SMALL, INK, True, ha='center')
    c.text(px[0] + 5, float(f.y(b.reduction_lower[0])) + 6, f'{num(b.reduction_pct[0], 1)}%', SMALL, INK, True, ha='center')
    c.text(px[-1] - 1, float(f.y(b.reduction_upper[6])) - 6, f'{num(b.reduction_pct[6], 1)}%', SMALL, INK, True, ha='center')
    c.text(px[-1] - 1, float(f.y(a.reduction_lower[6])) + 7, f'{num(a.reduction_pct[6], 1)}%', SMALL, INK, True, ha='center')
    ky = y1 + 30
    c.key(312, ky, 'Gain from unpaired participants, pairs and method unchanged', 'D', ORANGE, size=4.2, line=ORANGE)
    c.key(312, ky + 9.4, 'Gain from the correction, relative to the cross-sectional model', 's', BLUE, size=4.2, line=BLUE)
    for i, color in enumerate((ORANGE, ORANGE, BLUE, BLUE)):
        c.ax.plot([307 + i * 3.2], [ky + 18.8 + (0.9 if i % 2 else -0.9)], 'o', ms=1.7, mfc=color, mec='none', alpha=0.55, zorder=3)
    x = 321 + width('Single training subsets', SMALL)
    c.text(321, ky + 18.8, 'Single training subsets', SMALL, INK2)
    c.swatch(x + 20, ky + 18.8, (ORANGE, BLUE), '95% interval')
    r = 228
    c.panel('c', 2, r, 'The two gains in the other evaluation sets', '20 subsets')
    y0, y1 = r + 30, r + 98
    for k, sample in enumerate(('cv', 'AIBL', 'OASIS')):
        x0 = 32 + k * 122
        f, px, t = gains(c, x0, x0 + 108, y0, y1, sample, (-31, 46), (-20, 0, 20, 40), labels=k == 0, every=2, title=TITLES[sample],
                         ylabel='Reduction in MSE' if k == 0 else None, axis_title='Followed participants')
        c.text(px[0] + 5.5, float(f.y(t['D'].reduction_pct.iloc[0])) - 6.0, f"{num(t['D'].reduction_pct.iloc[0], 1)}%", SMALL, INK, True)
    c.panel('d', 400, r, 'Weight \u03bb of the correction')
    w = tab('Weights')
    w = w[w.evaluation_set == 'Internal test'].sort_values('followed')
    w = pd.concat([w[w.followed > 0], w[w.followed == 0]])
    f = Frame(c, 422, W - 4, y0, y1, (0, 1), (-0.04, 1.04))
    px = positions(422, W - 4, gap=14)
    f.yaxis([0, 0.5, 1], digits=1)
    line(c, f, px, w.weight_anchored.to_numpy(), ROSE, 'o', 4.0,
         band=(w.weight_anchored_min.to_numpy(), w.weight_anchored_max.to_numpy()))
    size_axis(c, px, y1, title='Followed participants', every=2)
    r = 362
    c.panel('e', 2, r, 'Gain by the number of unpaired participants', '100 subsets')
    u = tab('Gain by unpaired')
    u = u[u.metric.eq('mse') & u.model.eq(ANCH)]
    y0, y1 = r + 30, r + 98
    kinds = [(n, 'All followed' if n == 0 else f'{n} followed', *FOLLOW[n]) for n in (25, 100, 400, 0)]
    for k, sample in enumerate(('test', 'AIBL', 'OASIS')):
        x0 = 32 + k * 165
        f = Frame(c, x0, x0 + 153, y0, y1, (0, 1), (-7, 43))
        px = positions(x0, x0 + 150, SIZES, gap=22)
        f.yaxis([0, 20, 40], zero=0, suffix='%', labels=k == 0)
        if k == 0:
            c.text(x0 - 25, (y0 + y1) / 2, 'Reduction in MSE', FS, INK, ha='center', rotation=90)
        for (n, label, color, shape), dx in zip(kinds[::-1], (5.7, 1.9, -1.9, -5.7)):
            s = u[u.evaluation_set.eq(NAMES[sample]) & u.followed.eq(n)].set_index('unpaired_participants').loc[SIZES + ['all']]
            assert s.reduction_pct.between(-7, 43).all() and s.reduction_lower.min() > -7 and s.reduction_upper.max() < 43
            line(c, f, px, s.reduction_pct.to_numpy(), color, shape, z=6 if n == 25 else 5, dx=dx, ci=(s.reduction_lower.to_numpy(), s.reduction_upper.to_numpy()))
            for i, x in ((2, px[2] + dx), (-1, px[-1] + dx)) if n == 25 else ():      # 100 and all unpaired participants, given in the text
                c.text(x, float(f.y(s.reduction_upper.iloc[i])) - 4.6, f'{num(s.reduction_pct.iloc[i], 1)}%', SMALL, INK, True, ha='center')
        size_axis(c, px, y1, SIZES, title='Unpaired participants', half=8)
        c.text(x0 + 2, y0 - 13.4, TITLES[sample], SMALL, INK, True)
        c.text(x0 + 2, y0 - 6, f'{count(s.people.iloc[0])} people', TINY, INK2)
    x = 44
    for n, label, color, shape in kinds:
        x = c.key(x, y1 + 28, label, shape, color, size=4.2, line=color) + 24
    c.swatch(x, y1 + 28, [k[2] for k in kinds], '95% interval')
    c.save('two_gains', OUT)


# ============================================================================================ what the gain rests on
EXPERIMENTS = {'routes': 'Scans or scores', 'methods': 'Learning methods', 'transformer': 'Transformer', 'controls': 'Controls'}


def M(file, sample, metric='mse'):
    """Reductions of one of the EXPERIMENTS by model, reference and number of followed participants."""
    t = tab(EXPERIMENTS[file] + ', reductions')
    return t[(t.evaluation_set == NAMES[sample]) & (t.metric == metric)].set_index(['model', 'reference', 'followed']).sort_index()


def MS(file, sample, metric='mse'):
    t = tab(EXPERIMENTS[file] + ', error')
    return t[(t.evaluation_set == NAMES[sample]) & (t.metric == metric)].set_index(['model', 'followed']).sort_index()


def what_helps():
    c = Canvas(486)
    # ---------------------------------------------------------------- a: scans alone, scans with their scores
    c.panel('a', 2, 10, 'The scores carry the gain', '25 followed')
    top, row = 32, 28.0
    f = Frame(c, 82, 196, top, top + 4 * row, (-19, 45), (0, 1))
    vgrid(c, f, (0, 20, 40), '%', zero=0)
    c.text((f.x0 + f.x1) / 2, f.y1 + 16.6, 'Reduction in MSE by unpaired participants', FS, INK, ha='center')
    arms = [('anchored_scans_only', GRAY, 's', 3.8), ('anchored_shuffled_scores', DARK, 'v', 4.4), ('anchored_scores_only', TEAL, 'o', 4.2), (ANCH, ORANGE, 'D', 4.2)]
    for i, sample in enumerate(('test', 'cv', 'AIBL', 'OASIS')):
        y = top + row * (i + 0.5)
        t = M('routes', sample)
        if i:
            c.line(4, top + row * i, f.x1, top + row * i, GRID, 0.5, z=1)
        c.text(6, y - 4, TITLES[sample], SMALL, INK, True)
        c.text(6, y + 4, f"{count(t.people.iloc[0])} people", TINY, INK2)
        for k, (m, color, shape, size) in enumerate(arms):
            r = (M('controls', sample) if m == 'anchored_shuffled_scores' else t).loc[(m, ANCH0, 25)]
            assert -19 < r.reduction_lower and r.reduction_upper < 45
            f.hbar(r.reduction_pct, r.reduction_lower, r.reduction_upper, y + (k - 1.5) * 6.3, color, shape, size)
    ky = f.y1 + 28
    c.key(10, ky, 'Scans alone', 's', GRAY, size=3.8)
    c.key(96, ky, 'Scores exchanged between people', 'v', DARK, size=4.4)
    c.key(10, ky + 9.2, 'Scans with their scores', 'o', TEAL, size=4.2)
    c.key(96, ky + 9.2, 'Both, the main analysis', 'D', ORANGE, size=4.2)
    # ---------------------------------------------------------------- b: each method with and without the unpaired participants
    c.panel('b', 212, 10, 'Each method against itself without unpaired participants', '25 followed')
    groups = [('Learn from the scores of unpaired participants',
               [('routes', ANCH, ANCH0, 'Anchored regression'), ('transformer', ANCH, ANCH0, 'Anchored Transformer'), ('methods', 'surrogate_labels', 'surrogate_labels_without_unpaired', 'Surrogate labels'),
                ('methods', 'pretraining', 'pretraining_without_unpaired', 'Pretraining, fine-tuning'), ('methods', 'multitask', 'multitask_without_unpaired', 'Multitask learning')]),
              ('Learn from their scans alone', [('methods', 'pseudo_labels', 'pseudo_labels_without_unpaired', 'Pseudo-labeling')])]
    frames = {}
    for sample, x0, x1 in (('test', 352, 402), ('AIBL', 410, 460), ('OASIS', 468, 517)):
        frames[sample] = f = Frame(c, x0, x1, top, top + 4 * row, (-6, 47), (0, 1))
        vgrid(c, f, (0, 20, 40), '%', zero=0)
        c.text((x0 + x1) / 2, top - 6, TITLES[sample], SMALL, INK, True, ha='center')
    c.text((352 + 517) / 2, f.y1 + 16.6, 'Reduction in MSE by unpaired participants', FS, INK, ha='center')
    c.text(322, top - 6, 'MSE, internal test', TINY, INK2, ha='center')
    step, y = (4 * row - 2 * 10 - 2) / 6, top + 5
    for name, rows in groups:
        c.text(216, y, name, TINY, INK2)
        y += 10
        for file, m, ref, label in rows:
            v = MS(file, 'test').estimate
            c.text(221, y, label, SMALL, INK, m == ANCH and file == 'routes')
            c.text(322, y, f'{num(v.loc[(ref, 25)])} \u2192 {num(v.loc[(m, 25)])}', SMALL, INK2, ha='center')
            for sample, f in frames.items():
                r = M(file, sample).loc[(m, ref, 25)]
                f.hbar(r.reduction_pct, r.reduction_lower, r.reduction_upper, y, *((GRAY, 's', 3.8) if m == 'pseudo_labels' else (ORANGE, 'D', 4.2)))
            y += step
    # ---------------------------------------------------------------- c: the same inputs, anchored or not
    r = 202
    c.panel('c', 2, r, 'Anchoring against direct regression on the same inputs', 'both relative to the cross-sectional model')
    y0, y1 = r + 20, r + 100
    for k, sample in enumerate(('test', 'cv', 'AIBL', 'OASIS')):
        x0 = 34 + k * 123
        f = Frame(c, x0, x0 + 110, y0, y1, (0, 1), (-68, 33))
        px = positions(x0, x0 + 110, gap=16)
        f.yaxis([-60, -40, -20, 0, 20], zero=0, suffix='%', labels=k == 0)
        if k == 0:
            c.text(x0 - 27, (y0 + y1) / 2, 'Reduction in MSE', FS, INK, ha='center', rotation=90)
        for m, color, shape, size, dx in (('direct_regression', LAV, '^', 4.6, 2.6), (ANCH, ROSE, 'o', 4.4, -2.6)):
            t = ccurve(sample, m, CS)
            line(c, f, px, t.reduction_pct, color, shape, size, ci=(t.reduction_lower, t.reduction_upper), dx=dx, z=5 if m == 'direct_regression' else 6)
            if k == 0:                                                           # given in the text
                y = float(f.y(t.reduction_lower.iloc[0])) + 6.6 if m == 'direct_regression' else float(f.y(0)) - 5.6       # below the lower curve, above the reference line
                c.text(px[0] + 8, y, f'{num(t.reduction_pct.iloc[0], 1)}%', SMALL, INK, True, ha='center')
        size_axis(c, px, y1, title='Followed participants', every=2)
        c.text(x0 + 2, y0 - 6, TITLES[sample], SMALL, INK, True)
    ky = y1 + 30
    x = c.key(40, ky, 'Anchored', 'o', ROSE, line=ROSE) + 18
    x = c.key(x, ky, 'Direct regression, same inputs', '^', LAV, size=4.4, line=LAV) + 18
    c.line(x - 6, ky, x + 6, ky, INK2, 0.7)
    c.text(x + 9, ky, 'Cross-sectional model', SMALL, INK2)
    # ---------------------------------------------------------------- d: a pretrained tabular Transformer
    r = 352
    y0, y1 = r + 20, r + 100
    c.panel('d', 2, r, 'The two gains when a pretrained Transformer estimates the current and the future score')
    for k, sample in enumerate(('test', 'AIBL', 'OASIS')):
        t = M('transformer', sample)
        have = [n for n in SIZES if (ANCH, ANCH0, n) in t.index]
        x0 = 34 + k * 164
        f = Frame(c, x0, x0 + 152, y0, y1, (0, 1), (-20, 46))
        px = positions(x0, x0 + 152, have)
        f.yaxis([-20, 0, 20, 40], zero=0, suffix='%', labels=k == 0)
        if k == 0:
            c.text(x0 - 27, (y0 + y1) / 2, 'Reduction in MSE', FS, INK, ha='center', rotation=90)
        for g, dx in ((FOLLOWUP, 2.6), (UNPAIRED, -2.6)):
            v = t.loc[[(g['new'], g['ref'], n) for n in have + [0]]]
            line(c, f, px, v.reduction_pct.to_numpy(), g['color'], g['shape'], g['size'], ci=(v.reduction_lower.to_numpy(), v.reduction_upper.to_numpy()), z=6, dx=dx)
            for i, x in ((0, px[0] + 6), (-1, px[-1] - 1)) if k == 0 else ():       # the gains at both ends, as in the figure of the two gains
                top = (i == 0) == (g is UNPAIRED)
                c.text(x, float(f.y((v.reduction_upper if top else v.reduction_lower).iloc[i])) + (-4.6 if top else 6.6), f'{num(v.reduction_pct.iloc[i], 1)}%', SMALL, INK, True, ha='center')
        size_axis(c, px, y1, have, title='Followed participants')
        c.text(x0 + 2, y0 - 6, TITLES[sample], SMALL, INK, True)
    ky = y1 + 27
    x = c.key(40, ky, 'Gain from unpaired participants', 'D', ORANGE, size=4.2, line=ORANGE) + 20
    c.key(x, ky, 'Gain from the correction', 's', BLUE, size=4.2, line=BLUE)
    c.save('what_helps', OUT)


# ============================================================================================ the current score
def current_score():
    c = Canvas(372)
    # ---------------------------------------------------------------- a: the forecasts that a score makes possible, and the score itself
    y0, y1 = 24, 130
    c.panel('a', 2, 10, 'Error in people with a score', 'internal test, 821 people')
    f = Frame(c, 30, 252, y0, y1, (0, 1), (4.2, 10.2))
    px = positions(30, 252)
    f.yaxis([5, 6, 7, 8, 9, 10], digits=0)
    c.text(30 - 21, (y0 + y1) / 2, 'Mean squared error', FS, INK, ha='center', rotation=90)
    u = tab('Errors with the score')
    u = u[u.evaluation_set.eq(NAMES['test']) & u.metric.eq('mse') & u.reference.isna()].set_index(['model', 'followed'])
    get = lambda m: u.loc[m].loc[SIZES + [0]]
    v = tab('Score as a reference')
    img = v[v.evaluation_set.eq(NAMES['test']) & v.metric.eq('mse') & v.reference.isna() & v.model.eq(ANCH)].set_index('followed').loc[SIZES + [0]]
    carry = get('score_carried_forward').estimate.iloc[0]
    c.path([px[0] - 5, px[-1] + 5], [float(f.y(carry))] * 2, GRAY_D, 1.1, 2, ls=(0, (1.2, 1.8)))
    sup, inp, anc = get(SUP), get('anchored_score_an_input').estimate, get('anchored_on_the_score')
    assert set(sup.people) == {821} == set(img.people)
    line(c, f, px, sup.estimate, BLUE, 's', 3.8, band=(sup.subset_5pct, sup.subset_95pct))
    line(c, f, apart(px, -3.8), inp, TEAL, 's', 3.8, z=5)
    line(c, f, px, img.estimate, ROSE, 'o', 4.2, z=5)
    line(c, f, apart(px, 3.8), anc.estimate, DARK, 'o', 4.2, band=(anc.subset_5pct, anc.subset_95pct), z=6)
    assert max(k.max() for k in (sup.estimate, inp, anc.estimate, img.estimate)) < 10.2 and anc.subset_95pct.max() < 10.2
    beyond(c, f, px[0], sup.subset_95pct.iloc[0], BLUE)
    size_axis(c, px, y1, title='Followed participants')
    for x, e, dy, ha in ((px[-1], img.estimate.iloc[-1], -6.8, 'center'), (px[-1] - 10, carry, -5.2, 'center'), (px[-1] + 9.5, anc.estimate.iloc[-1], 0.3, 'left')):      # the errors given in the text
        c.text(x, float(f.y(e)) + dy, num(e), SMALL, INK, True, ha=ha)
    ky, xs = y1 + 30, (40, 148)
    c.key(xs[0], ky, 'Anchored, imaging alone', 'o', ROSE, size=4.2, line=ROSE)
    c.ax.plot([xs[1] - 6, xs[1] + 6], [ky] * 2, color=GRAY_D, lw=1.1, ls=(0, (1.2, 1.8)), zorder=3)
    c.text(xs[1] + 9, ky, 'Current score carried forward', SMALL, INK2)
    c.key(xs[0], ky + 9.4, 'Anchored, score an input', 's', TEAL, size=3.8, line=TEAL)
    c.key(xs[1], ky + 9.4, 'Supervised, score and scan', 's', BLUE, size=3.8, line=BLUE)
    c.key(xs[0], ky + 18.8, 'Anchored on the score', 'o', DARK, size=4.2, line=DARK)
    c.swatch(xs[1], ky + 18.8, (DARK, BLUE), 'Middle 90 of 100 subsets')
    # ---------------------------------------------------------------- b: the score against imaging, and the forecast from the score against the score
    bx = 282
    c.panel('b', bx, 10, 'The score as a reference', 'all follow-up in training')
    v = v[v.followed.eq(0) & v.reference.notna()].set_index(['evaluation_set', 'metric', 'model', 'reference'])
    steps = [('score_carried_forward', ANCH, GRAY_D, 's', 3.9), ('anchored_on_the_score', 'score_carried_forward', DARK, 'o', 4.2)]
    for metric, title, x0, x1, lim, ticks in (('mse', 'Squared error', 342, 426, (-76, 64), (-50, 0, 50)), ('mae', 'Absolute error', 438, W - 4, (-24, 32), (-20, 0, 20))):
        f = Frame(c, x0, x1, y0 + 8, y1, lim, (0, 1))
        vgrid(c, f, ticks, '%', zero=0)
        c.text((x0 + x1) / 2, y0 + 2, title, SMALL, INK, True, ha='center')
        for i, sample in enumerate(('test', 'AIBL', 'OASIS')):
            y = y0 + 8 + (y1 - y0 - 8) * (i + 0.5) / 3
            for (new, ref, color, shape, size), dy in zip(steps, (-5, 5)):
                r = v.loc[(NAMES[sample], metric, new, ref)]
                assert lim[0] < r.reduction_lower and r.reduction_upper < lim[1], (sample, metric, new)
                f.hbar(r.reduction_pct, r.reduction_lower, r.reduction_upper, y + dy, color, shape, size)
            if metric == 'mse':
                c.text(bx + 4, y - 4, TITLES[sample], SMALL, INK, True)
                c.text(bx + 4, y + 4, f'{count(r.people)} people', TINY, INK2)
    c.text((342 + W - 4) / 2, y1 + 16.6, 'Reduction in error', FS, INK, ha='center')
    c.key(bx + 10, ky, 'Current score carried forward, against imaging alone', 's', GRAY_D, size=3.9)
    c.key(bx + 10, ky + 9.4, 'Anchored on the score, against the score carried forward', 'o', DARK, size=4.2)
    c.swatch(bx + 10, ky + 18.8, (GRAY_D, DARK), '95% interval')
    # ---------------------------------------------------------------- c: three uses of the person's score in three evaluation sets
    r = 202
    y0, y1 = r + 34, r + 128
    c.panel('c', 2, r, 'Gain from unpaired participants by the use of the score', 'people with a score')
    t = tab('Uses of the score')
    t = t[t.metric.eq('mse') & t.contrast.eq('unpaired participants added')]
    rules = [('not used', 'Score not used', ORANGE, 'D', 4.0, -4.0), ('input', 'Score an input, forecast starts from imaging', TEAL, 's', 3.7, 0.0),
             ('input and anchor', 'Forecast starts from the score', DARK, 'o', 4.0, 4.0)]
    for k, sample in enumerate(('test', 'AIBL', 'OASIS')):
        x0 = 34 + k * 108
        f = Frame(c, x0, x0 + 98, y0, y1, (0, 1), (-9, 44))
        px = positions(x0, x0 + 97, gap=16)
        f.yaxis([0, 20, 40], zero=0, suffix='%', labels=k == 0)
        if k == 0:
            c.text(x0 - 27, (y0 + y1) / 2, 'Reduction in MSE', FS, INK, ha='center', rotation=90)
        s = t[(t.evaluation_set == NAMES[sample]) & (t.participants == 'with a score')]
        for rule, label, color, shape, size, dx in rules:
            v = s[s.score_of_person.eq(rule)].set_index('followed').loc[SIZES + [0]]
            assert v.reduction_lower.min() > -9 and v.reduction_upper.max() < 44, (sample, rule)
            line(c, f, px, v.reduction_pct.to_numpy(), color, shape, size, z=6 if rule == 'not used' else 5, ci=(v.reduction_lower.to_numpy(), v.reduction_upper.to_numpy()), dx=dx)
            if k == 0:                                                           # the three gains given in the text
                x, y, ha = {'not used': (px[0] + 3, float(f.y(v.reduction_upper.iloc[0])) - 4.2, 'center'), 'input': (px[0] + 7.5, float(f.y(v.reduction_pct.iloc[0])) - 0.4, 'left'),
                            'input and anchor': (px[0] + 4, float(f.y(v.reduction_pct.iloc[0])) + 7.6, 'center')}[rule]
                c.text(x, y, f'{num(v.reduction_pct.iloc[0], 1)}%', SMALL, INK, True, ha=ha)
        size_axis(c, px, y1, title='Followed participants', every=2, half=6.5)
        c.text(x0 + 2, y0 - 13.4, TITLES[sample], SMALL, INK, True)
        c.text(x0 + 2, y0 - 6, f'{count(s.people.iloc[0])} people', TINY, INK2)
    ky = y1 + 30
    x = c.key(40, ky, rules[0][1], 'D', ORANGE, size=4.2, line=ORANGE) + 20
    c.key(x, ky, rules[1][1], 's', TEAL, size=3.9, line=TEAL)
    x = c.key(40, ky + 9.4, rules[2][1], 'o', DARK, size=4.2, line=DARK) + 20
    c.swatch(x, ky + 9.4, [k[2] for k in rules], '95% interval')
    # ---------------------------------------------------------------- d: scans without a score
    dx = 366
    c.panel('d', dx, r, 'Scans without a score', '25 followed')
    f = Frame(c, dx + 76, W - 4, r + 20, y1, (-4, 58), (0, 1))
    vgrid(c, f, (0, 20, 40), '%', zero=0)
    c.text((f.x0 + f.x1) / 2, f.y1 + 16.6, 'Reduction in MSE', FS, INK, ha='center')
    y = r + 25
    for sample in ('test', 'AIBL'):
        c.text(dx + 4, y, TITLES[sample], SMALL, INK, True)
        for i, (group, label) in enumerate((('pairs without a score', 'No eligible score'), ('with a score', 'With a score, not used'))):
            v = one(t[(t.evaluation_set == NAMES[sample]) & (t.followed == 25) & (t.score_of_person == 'not used') & (t.participants == group)])
            yy = y + 15.4 + i * 21.4
            c.text(dx + 4, yy - 6.6, label, SMALL, INK2)
            c.text(dx + 4, yy, f'{count(v.pairs)} pairs, {count(v.people)} people', TINY, INK2)
            c.text(dx + 4, yy + 6.4, f'MSE {num(v["without"])} \u2192 {num(v.with_unpaired)}', TINY, INK2)
            f.hbar(v.reduction_pct, v.reduction_lower, v.reduction_upper, yy, *((ORANGE, 'D', 4.2) if group == 'with a score' else (LAV, '^', 4.6)))
        y += 53.6
    c.save('current_score', OUT)


def vgrid(c, f, ticks, suffix='', digits=0, zero=None, names=None):
    for i, t in enumerate(ticks):
        x, strong = float(f.x(t)), zero is not None and t == zero
        c.line(x, f.y0, x, f.y1, INK2 if strong else GRID, 0.7 if strong else 0.5, z=1)
        c.line(x, f.y1, x, f.y1 + 2.4, INK2, 0.6)
        if names is None or names[i]:
            c.text(x, f.y1 + 7.4, names[i] if names else num(t, digits) + suffix, SMALL, INK2, ha='center')
    c.line(f.x0, f.y1, f.x1, f.y1, INK2, 0.6)


# ============================================================================================ other scales, tracers and studies
SCALES = [('MMSE', 'MMSE'), ('MoCA', 'MoCA'), ('ADAS13', 'ADAS-Cog 13'), ('CDRSB', 'CDR-SB')]
FAMILY = {'AV45': 'Amyloid', 'FBB': 'Amyloid', 'PIB': 'Amyloid', 'AV1451': 'Tau', 'MK6240': 'Tau', 'PI2620': 'Tau', 'FDG': 'FDG'}
SHORT = {'ADAS13': 'ADAS-Cog 13', 'CDRSB': 'CDR-SB', 'HABS_HD': 'HABS-HD', 'AV1451': 'FTP', 'AV45': 'FBP', 'PIB': 'PiB',
         'MK6240': 'MK-6240', 'PI2620': 'PI-2620'}


@lru_cache(maxsize=None)
def tasks():
    """One row per task and evaluation set: error of the main models, and the gains at every size."""
    s, c = tab('Task scores'), tab('Task contrasts')
    gains = [('unp', ANCH0), ('anchor', CS)]
    rows = []
    for (sample, task), g in s.groupby(['evaluation_set', 'task']):
        e = g.set_index('model').estimate
        row = dict(sample={'Internal test': 'test', 'Cross-validation': 'cv'}[sample], task=task, gain=e['training_mean'] - e[ANCH],
                   share=(e['training_mean'] - e[CS]) / (e['training_mean'] - e[ANCH]))
        t = c[(c.evaluation_set == sample) & (c.task == task) & (c.model == ANCH)]
        for name, ref in gains:
            for n, *v in t.loc[t.reference == ref, ['followed', 'reduction_pct', 'reduction_lower', 'reduction_upper']].itertuples(index=False):
                row[f'{name}_{int(n)}'], row[f'{name}_{int(n)}_lo'], row[f'{name}_{int(n)}_hi'] = v
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(['sample', 'task'], ignore_index=True)
    t[['study', 'tracer', 'scale']] = t.task.str.split('/', expand=True)
    return t.assign(family=t.tracer.map(FAMILY))


def uses():
    """Gain from unpaired participants in every single task under the three uses of the score."""
    t = tab('Uses of the score, tasks')
    t = t[t.quantity.eq('unpaired participants added') & t.score_of_person.isin(['not used', 'input', 'input and anchor'])]
    t = t.assign(sample=t.score_of_person.map({'not used': 'blind', 'input': 'image', 'input and anchor': 'start'}), gain=t.reduction_pct).sort_values(['sample', 'task'], ignore_index=True)
    t[['study', 'tracer', 'scale']] = t.task.str.split('/', expand=True)
    return t.assign(family=t.tracer.map(FAMILY))


def swarm(xs, step):
    """Vertical offsets that keep points with nearby x apart (a simple beeswarm)."""
    order = np.argsort(xs)
    placed, out = [], np.zeros(len(xs))
    for i in order:
        k = 0
        while True:
            off = (k + 1) // 2 * (1 if k % 2 else -1) * step
            if all(abs(xs[i] - px) >= step or abs(off - po) >= step for px, po in placed):
                break
            k += 1
        placed.append((xs[i], off))
        out[i] = off
    return out


def strips(c, x0, x1, y0, groups, column, lim, ticks, looks, suffix='%', zero=None, scale=1., row=30, digits=0, title=None, names=True, axis=True):
    """One row per group with every task as a point, in one lane per kind of point, each lane with its median."""
    f = Frame(c, x0, x1, y0, y0 + row * len(groups), lim, (0, 1))
    for t in ticks:
        strong = zero is not None and t == zero
        c.line(float(f.x(t)), y0, float(f.x(t)), f.y1, INK2 if strong else GRID, 0.7 if strong else 0.5, z=1)
        if axis:
            c.line(float(f.x(t)), f.y1, float(f.x(t)), f.y1 + 2.4, INK2, 0.6)
            c.text(float(f.x(t)), f.y1 + 7.4, num(t, digits) + suffix, SMALL, INK2, ha='center')
    c.line(x0, f.y1, x1, f.y1, INK2 if axis else GRID, 0.6)
    if title:
        c.text((x0 + x1) / 2, f.y1 + 16.6, title, FS, INK, ha='center')
    for i, (name, g) in enumerate(groups):
        yc = y0 + row * (i + 0.5)
        if i:
            c.line(x0 - (62 if names else 0), y0 + row * i, x1, y0 + row * i, GRID, 0.5, z=1)
        if names:
            c.text(x0 - 60, yc - 4, name, SMALL, INK, True)
            c.text(x0 - 60, yc + 4, f"{(g['sample'] == 'cv').sum()} tasks, {(g['sample'] == 'test').sum()} tested", TINY, INK2)
        lanes, half = {2: ((0.30, 0.70), 0.225), 3: ((0.19, 0.50, 0.81), 0.145)}[len(looks)]
        for (smp, (color, shape, size)), part in zip(looks.items(), lanes):
            v = g.loc[g['sample'] == smp, column].dropna().to_numpy(float) * scale
            if not len(v):
                continue
            assert lim[0] <= v.min() and v.max() <= lim[1]
            y, px = y0 + row * (i + part), f.x(v)
            off = swarm(px, size * 0.86)
            off = off * min(1, (row * (half - 0.015) - 0.6) / max(np.abs(off).max(), 1e-9))        # keep a crowded lane inside its band
            for x, o in zip(px, off):
                c.mark(x, y + o, shape, color, 'white', size, 0.45, 5)
            m = float(f.x(np.median(v)))
            c.path([m, m], [y - row * half, y + row * half], INK, 1.1, 6)
    return f


def across(c, x0, x1, y0, y1, g, ylim, ticks, ylabel=None, sizes=(25, 50, 100, 200, 400), label=False):
    """Median and interquartile range over tasks of the two gains, by training size, with the medians at 25 and 400 as numbers."""
    f = Frame(c, x0, x1, y0, y1, (0, 1), ylim)
    sizes = list(sizes)
    px = positions(x0, x1, sizes, gap=18)
    f.yaxis(list(ticks), zero=0, suffix='%')
    if ylabel:
        c.text(x0 - 25, (y0 + y1) / 2, ylabel, FS, INK, ha='center', rotation=90)
    for name, color, shape, dx in (('anchor', BLUE, 's', 2.6), ('unp', ORANGE, 'D', -2.6)):
        q = np.array([[g[f'{name}_{n}'].quantile(p) for p in (.25, .5, .75)] for n in sizes + [0]])
        line(c, f, px, q[:, 1], color, shape, ci=(q[:, 0], q[:, 2]), dx=dx, z=5)
        for i, x in ((0, px[0] + 6), (len(sizes) - 1, px[len(sizes) - 1])) if label else ():
            top = (i == 0) == (name == 'unp')
            c.text(x, float(f.y(q[i, 2 if top else 0])) + (-4.6 if top else 6.6), f'{num(q[i, 1], 1)}%', SMALL, INK, True, ha='center')
    size_axis(c, px, y1, sizes, title='Followed participants')
    assert all(g[f'unp_{n}'].notna().all() for n in sizes + [0])
    return f


def single_tasks():
    t = tasks()
    c = Canvas(419)
    x0s, wd, row, top = (74, 308), 190, 28.0, 24
    u = uses()
    rows = lambda t: ([(name, t[t.scale == key]) for key, name in SCALES], [(name, t[t.family == name]) for name in ('Amyloid', 'Tau', 'FDG')])
    cut = top + row * len(SCALES) + 9
    lim, ticks, axis = (-27, 42), [-20, 0, 20, 40], 'Reduction in MSE, 25 followed'
    cols = [('a', 'Gain from unpaired participants', '', rows(t), 'unp_25', {'test': (ORANGE, 'D', 3.6), 'cv': (SLATE, 's', 3.2)}),
            ('b', 'The same gain by the use of the score', 'people with a score', rows(u), 'gain', {'blind': (ORANGE, 'D', 3.4), 'image': (TEAL, 's', 3.1), 'start': (DARK, 'o', 3.5)})]
    for k, (letter, title, note, (scales, fams), col, looks) in enumerate(cols):
        c.panel(letter, 2 if k == 0 else 276, 10, title, *([note] if note else []))
        for groups, y in ((scales, top), (fams, cut)):
            strips(c, x0s[k], x0s[k] + wd, y, groups, col, lim, ticks, looks, zero=0, row=row, title=axis if groups is fams else None, names=k == 0, axis=groups is fams)
    y0, y1 = 295, 379
    r = 281
    for letter, x, sample, lab in (('c', 2, 'test', 'The two gains in test participants'), ('d', 276, 'cv', 'The two gains in cross-validation')):
        fixed = t[(t['sample'] == sample) & t.unp_400.notna()]
        c.panel(letter, x, r, lab, f'the {len(fixed)} tasks with every size')
        across(c, x + 32, x + (248 if x < 10 else W - 4 - x), y0, y1, fixed, (-10, 36), (0, 10, 20, 30), ylabel='Reduction in MSE' if letter == 'c' else None, label=letter == 'c')
    ky = 257                                                                     # each legend under its panel
    x = c.key(x0s[0] + 4, ky, 'Test participants', 'D', ORANGE, size=4.2) + 14
    x = c.key(x, ky, 'Cross-validation', 's', SLATE, size=3.6) + 14
    c.path([x, x], [ky - 4, ky + 4], INK, 1.2, 6)
    c.text(x + 5, ky, 'Median of the tasks', SMALL, INK2)
    x = c.key(x0s[1] + 4, ky, 'Score not used', 'D', ORANGE, size=4.2) + 14
    c.key(x, ky, 'Score an input, forecast starts from imaging', 's', TEAL, size=3.9)
    c.key(x0s[1] + 4, ky + 9.4, 'Forecast starts from the score', 'o', DARK, size=4.2)
    ky = 409
    x = c.key(40, ky, 'Gain from unpaired participants', 'D', ORANGE, size=4.2, line=ORANGE) + 18
    x = c.key(x, ky, 'Gain from the correction', 's', BLUE, size=4.2, line=BLUE) + 18
    c.swatch(x, ky, (ORANGE, BLUE), 'Middle half of the tasks')
    c.save('single_tasks', OUT)


# ============================================================================================ Supplementary figures
def where_followup_helps():
    c = Canvas(164)
    y0, y1 = 28, 140
    # ---------------------------------------------------------------- a: what all follow-up adds
    c.panel('a', 2, 10, 'Gain from the correction', 'all pairs')
    rows = [('test', 'Internal test', True), ('test:ADNI', 'ADNI', False), ('test:HABS_HD', 'HABS-HD', False),
            ('cv', 'Cross-validation', True), ('AIBL', 'AIBL', True), ('OASIS', 'OASIS-3', True)]
    f = Frame(c, 66, 164, y0, y1, (-34, 34), (0, 1))
    vgrid(c, f, (-30, -15, 0, 15, 30), zero=0, names=[num(-30, 0) + '%', '', '0%', '', '30%'])
    c.text((66 + 164) / 2, y1 + 16.6, 'Reduction in MSE', FS, INK, ha='center')
    for i, (key, label, main) in enumerate(rows):
        y = y0 + 10 + i * 18.4
        t = C(key, ANCH, CS)
        f.hbar(t.reduction_pct, t.reduction_lower, t.reduction_upper, y, BLUE, 's', 4.4 if main else 3.4)
        c.text(6 + (0 if main else 7), y - 3.2, label, SMALL, INK if main else INK2, main)
        c.text(6 + (0 if main else 7), y + 4.2, f'{count(t.people)} people', TINY, INK2)
    # ---------------------------------------------------------------- b: where the error lies
    bx = 182
    c.panel('b', bx, 10, 'Error by observed change')
    st = tab('Error by change')
    st = st[(st.evaluation_set == 'Internal test') & (st.metric == 'mse')].set_index(['stratum', 'model'])
    strata = [('stable or improved', 'Lost fewer than 2 points'), ('declined 2 to 3', 'Lost 2 or 3 points'),
              ('declined 4 or more', 'Lost 4 points or more')]
    total = st.loc[('all', CS), 'people']
    for k, (key, label) in enumerate(strata):
        y = y0 + 2 + k * 9
        c.chip(bx + 8, y, (GRAY_L, GRAY_M, GRAY)[k], size=4.8)
        c.text(bx + 16, y, label, SMALL, INK2)
        c.text(bx + 152, y, f"{round(100 * st.loc[(key, CS), 'people'] / total)}% of people", SMALL, INK2, ha='right')
    f = Frame(c, bx + 8, bx + 152, y0 + 36, y1, (0, 9.2), (0, 1))
    vgrid(c, f, (0, 2, 4, 6, 8))
    c.text((f.x0 + f.x1) / 2, y1 + 16.6, 'Contribution to MSE', FS, INK, ha='center')
    for i, (model, name, shades, shape) in enumerate(((CS, 'Cross-sectional', (ORANGE_L, ORANGE_M, ORANGE), 'D'),
                                                      (ANCH, 'Anchored, all pairs', (ROSE_L, ROSE_M, ROSE), 'o'))):
        y = y0 + 56 + i * 33
        c.mark(f.x0 + 3, y - 7, shape, shades[2], 'white', 4.2)
        c.text(f.x0 + 9, y - 7, name, SMALL, INK, True)
        left = 0.
        for k, (key, label) in enumerate(strata):
            part = st.loc[(key, model), 'estimate'] * st.loc[(key, model), 'people'] / total
            a, b = float(f.x(left)), float(f.x(left + part))
            c.rect(a + (0.8 if k else 0), y, b - a - (0.8 if k else 0), 14, fc=shades[k], r=1.3, z=2)
            c.text((a + b) / 2, y + 7, num(part), TINY, 'white' if k == 2 and shades[2] != ORANGE else INK, k == 2, ha='center')
            left += part
        c.text(float(f.x(left)) + 3, y + 7, num(left), TINY, INK2)
    # ---------------------------------------------------------------- c: a few low scorers
    lx = 352
    c.panel('c', lx, 10, 'A few low scorers')
    lo = tab('Low scorers')
    lo = lo[lo.metric.eq('mse')].set_index(['followed', 'contrast'])
    un, fo = lo.loc[(25, 'unpaired participants added')], lo.loc[(0, 'correction added')]
    few, rest = int(un.below), int(un.rest)
    bars = [('Participants', few / (few + rest), (GRAY_L, INK2)), ('Gain from unpaired, 25 followed', un.share_of_gain, (ORANGE_L, ORANGE)),
            ('Gain from the correction, all pairs', fo.share_of_gain, (BLUE_L, BLUE))]
    bw = 128
    for i, (label, q, (light, dark)) in enumerate(bars):
        y = y0 + 1 + i * 17.4
        c.text(lx + 8, y, label, SMALL, INK2)
        c.rect(lx + 8, y + 4.6, bw, 7, fc=light, r=1.2, z=2)
        c.rect(lx + 8, y + 4.6, bw * q, 7, fc=dark, r=1.2, z=3)
        c.text(lx + 8 + bw + 4, y + 8.1, f'{round(100 * q)}%', SMALL, INK, True)
    f = Frame(c, lx + 70, W - 6, y0 + 60, y1, (-7, 25), (0, 1))
    vgrid(c, f, (0, 10, 20), '%', zero=0)
    c.text((f.x0 + f.x1) / 2, y1 + 16.6, 'Reduction in MSE', FS, INK, ha='center')
    for i, (g, n, r) in enumerate(((UNPAIRED, 25, un), (FOLLOWUP, 0, fo))):
        w = C('test', g['new'], g['ref'], n)
        y = y0 + 68 + i * 24
        f.hbar(w.reduction_pct, w.reduction_lower, w.reduction_upper, y, g['color'], g['shape'], 4.4)
        f.hbar(r.reduction_pct, r.reduction_lower, r.reduction_upper, y + 10, g['color'], g['shape'], 3.4)
        c.text(lx + 8, y, f'All {count(few + rest)}', SMALL, INK2)
        c.text(lx + 8, y + 10, f'Other {count(rest)}', SMALL, INK2)
    c.save('where_followup_helps', OUT)


def nice(lo, hi, target=4):
    """Axis limits and ticks that cover lo..hi with about `target` round ticks."""
    span = hi - lo
    step = min((1, 2, 2.5, 5, 10, 0.5, 0.25, 0.2, 0.1, 0.05), key=lambda s: abs(span / s - target))
    a, b = np.floor(lo / step) * step, np.ceil(hi / step) * step
    ticks = np.round(np.arange(a, b + step / 2, step), 6)
    digits = 0 if step >= 1 else (1 if step >= 0.1 else 2)
    return (a - 0.04 * (b - a), b + 0.04 * (b - a)), list(ticks), digits


def auto_learning(c, x0, x1, y0, y1, sample, metric, **kw):
    vals = np.concatenate([curve(sample, m, metric=metric).estimate.to_numpy() for m in ('training_mean', SUP, CS, ANCH)])
    lim, ticks, digits = nice(vals.min(), min(vals.max(), np.percentile(vals, 100)))
    return learning(c, x0, x1, y0, y1, sample, lim, ticks, metric=metric, digits=digits, **kw)


def error_by_size():
    c = Canvas(320)
    c.panel('a', 2, 10, 'Mean squared error')
    c.panel('b', 2, 176, 'Mean absolute error')
    models_row(c, 38, 26)
    for row, (metric, label, y0) in enumerate((('mse', 'Mean squared error', 52), ('mae', 'Mean absolute error', 206))):
        for k, sample in enumerate(('test', 'cv', 'AIBL', 'OASIS')):
            x0 = 32 + k * 124
            auto_learning(c, x0, x0 + 104, y0, y0 + 90, sample, metric, every=2, axis_title='Followed participants',
                          ylabel=label if k == 0 else None, title='stack')
    c.save('error_by_size', OUT)


def each_task():
    t = tasks()
    sh = tab('Task shares')
    sh = sh.assign(sample=sh.evaluation_set.map({'Internal test': 'test', 'Cross-validation': 'cv'})).set_index(['sample', 'task'])
    names = sorted(t.task.unique())
    row = 8.4
    top = 26
    c = Canvas(top + row * len(names) + 34)
    cols = [('Share, cross-sectional', 'share', (0, 1.6), [0, 0.5, 1.0, 1.5], ORANGE, 'D', 0, '%'),
            ('Unpaired added, 25 followed', 'unp_25', (-25, 65), [-20, 0, 20, 40, 60], ORANGE, 'D', 0, '%'),
            ('Correction added, all pairs', 'anchor_0', (-25, 65), [-20, 0, 20, 40, 60], BLUE, 's', 0, '%')]
    for i, task in enumerate(names):
        y = top + row * (i + 0.5)
        study, tracer, scale = task.split('/')
        c.text(4, y, f'{SHORT.get(study, study)}', TINY, INK, True)
        c.text(40, y, f'{SHORT.get(tracer, tracer)}', TINY, INK2)
        c.text(72, y, f'{SHORT.get(scale, scale)}', TINY, INK2)
        if i % 2 == 0:
            c.rect(2, y - row / 2, W - 4, row, fc=BAND, z=0)
    for j, (title, col, lim, ticks, color, shape, digits, suffix) in enumerate(cols):
        x0 = 118 + j * 136
        f = Frame(c, x0, x0 + 120, top, top + row * len(names), lim, (0, 1))
        c.panel('abc'[j], x0 - 5, top - 13, title)
        vgrid(c, f, ticks, suffix, digits, zero=1.0 if col == 'share' else 0, names=[f'{round(100 * v)}%' for v in ticks] if col == 'share' else None)
        for i, task in enumerate(names):
            y = top + row * (i + 0.5)
            for smp, dy in (('cv', 1.7), ('test', -1.7)):
                g = t[(t.task == task) & (t['sample'] == smp)]
                if g.empty:
                    continue
                g = g.iloc[0]
                if col == 'share':
                    if g.gain <= 0 or (smp, task) not in sh.index:
                        continue
                    v, lo, hi = sh.loc[(smp, task), ['estimate', 'lower', 'upper']]
                else:
                    if col not in g or not np.isfinite(g[col]):
                        continue
                    v, lo, hi = g[col], g[col + '_lo'], g[col + '_hi']
                filled = smp == 'test'
                a, b = np.clip([lo, hi], *lim)
                look = color if filled else SLATE
                c.interval(float(f.x(a)), y + dy, float(f.x(b)), y + dy, look, 1.9)
                out = v < lim[0] or v > lim[1]
                c.mark(float(f.x(np.clip(v, *lim))), y + dy, ('<' if v < lim[0] else '>') if out else shape if filled else 'o', look,
                       'white', 3.6 if filled else 3.2, 0.5, 5)
    c.text(4, top - 13, 'Study', TINY, INK3, va='baseline')
    c.text(40, top - 13, 'Tracer', TINY, INK3, va='baseline')
    c.text(72, top - 13, 'Scale', TINY, INK3, va='baseline')
    ky = top + row * len(names) + 26
    x = c.key(124, ky, 'Test participants', 'D', ORANGE, size=4.0) + 12
    x = c.key(x, ky, 'Cross-validation', 'o', SLATE, size=3.6) + 12
    c.mark(x, ky, '>', SLATE, 'white', 3.6)
    c.text(x + 6, ky, 'Beyond the axis', SMALL, INK2)
    c.save('each_task', OUT)


# ============================================================================================ change in the score, and groups of people
def three_forecasts(c, sheet, x0, x1, y0, y1, lim, ticks, label, digits=0, suffix='', show=1, below=7.5, **where):
    """Three forecasts from the scan by the number of followed participants, with intervals for the anchored ones."""
    t = tab(sheet)
    for k, v in where.items():
        t = t[t[k].eq(v)]
    f, px = Frame(c, x0, x1, y0, y1, (0, 1), lim), positions(x0, x1)
    f.yaxis(ticks, digits=digits, suffix=suffix)
    c.text(x0 - 25, (y0 + y1) / 2, label, FS, INK, ha='center', rotation=90)
    dash = (0, (3.2, 1.6))
    for model, tone, fc, ec, shape, size, ls, dx in ((CS, ORANGE, ORANGE, 'white', 'D', 3.8, dash, 4.), (ANCH0, ROSE_M, 'white', ROSE, 'o', 3.6, '-', -4.), (ANCH, ROSE, ROSE, 'white', 'o', 4.4, '-', 0.)):
        v = t[t.model.eq(model)].set_index('followed').loc[SIZES + [0], ['estimate', 'lower', 'upper']]
        line(c, f, px, v.estimate.to_numpy(), tone, shape, size, fc=fc, ec=ec, ew=.6 if ec == 'white' else .9, ls=ls, dx=dx, z=6 if model == ANCH else 5)
        if model == CS:
            continue
        shadow, q, low = GRAY if model == ANCH0 else ROSE, apart(px, dx), model == ANCH0
        lo, hi = f.y(f.clip(v.lower)), f.y(f.clip(v.upper))
        c.fill(np.r_[q[:-1], q[-2::-1]], np.r_[lo[:-1], hi[-2::-1]], shadow, .17, 1)
        c.interval(q[-1], lo[-1], q[-1], hi[-1], shadow)
        c.text(px[0] + (5 if low else 1), float(f.y(v.estimate.iloc[0])) + (below if low else -7), num(v.estimate.iloc[0], show) + suffix, SMALL, INK, True, ha='left' if low else 'center')
    size_axis(c, px, y1)
    return f, px, t


def change_and_groups():
    c, dots = Canvas(396), (0, (1.2, 1.8))
    y0, y1 = 24, 128
    c.panel('a', 2, 10, 'Same current score, different later score', 'internal test, 821 people')
    f, px, _ = three_forecasts(c, 'Ordering by training size', 38, 236, y0, y1, (48.5, 65), (50, 55, 60, 65), 'Pairs in the right order', suffix='%', evaluation_set='Internal test')
    c.path([px[0] - 5, px[-1] + 5], [float(f.y(50))] * 2, GRAY_D, 1.1, 2, ls=dots)
    c.text(px[-1] + 4, float(f.y(50)) - 5, 'by chance', TINY, INK2, ha='right')
    c.panel('b', 270, 10, 'People who lost 3 points or more', 'internal test, 103 of 821')
    f, px, t = three_forecasts(c, 'Loss of points', 312, W - 6, y0, y1, (.56, .80), (.60, .65, .70, .75, .80), 'Area under the curve', digits=2, show=2, below=14.5, evaluation_set='Internal test', loss_points='3 or more')
    alone = one(t[t.model.eq('score_carried_forward')]).estimate
    c.path([px[0] - 5, px[-1] + 5], [float(f.y(alone))] * 2, GRAY_D, 1.1, 2, ls=dots)
    c.text(px[-1] + 4, float(f.y(alone)) + 6.4, f'current score alone, {num(alone)}', TINY, INK2, ha='right')
    x = c.key(38, y1 + 30, 'Anchored', 'o', ROSE, size=4.2, line=ROSE) + 14
    x = c.key(x, y1 + 30, 'Anchored without unpaired', 'o', 'white', ROSE, 3.6, .9, line=ROSE_M) + 14
    x = c.key(x, y1 + 30, 'Cross-sectional', 'D', ORANGE, size=3.8, line=ORANGE, ls=(0, (3.2, 1.6))) + 14
    c.swatch(x, y1 + 30, (GRAY, ROSE), '95% interval')
    # ---------------------------------------------------------------- c: the two gains by group
    r = 182
    c.panel('c', 2, r + 10, 'The two gains by group of participants', 'internal test, 100 subsets with 25 followed')
    g = tab('Groups, error and gains')
    people = [p for p in g.participants.unique() if not p.startswith(('ADNI', 'HABS'))]
    top, row = r + 34, 11.6
    bottom = top + row * len(people) + 2
    for q, n, title, x0, color, shape in (('unpaired participants added', 25, 'Unpaired participants, 25 followed', 146, ORANGE, 'D'), ('correction added', 0, 'Correction, all followed', 336, BLUE, 's')):
        f = Frame(c, x0, x0 + 100, top, bottom, (-19, 39), (0, 1))
        vgrid(c, f, (-10, 0, 10, 20, 30), '%', zero=0)
        c.text(x0, top - 7, title, SMALL, INK, True)
        c.text(x0 + 50, bottom + 16.6, 'Reduction in MSE', FS, INK, ha='center')
        v = g[g.contrast.eq(q) & g.followed.eq(n)].set_index('participants')
        for i, p in enumerate(people):
            y, k = top + row * (i + .5) + 1, v.loc[p]
            f.hbar(k.reduction_pct, k.reduction_lower, k.reduction_upper, y, color, shape, 4.2)
            c.text(x0 + 106, y, f'{num(k.reduction_pct, 1)} ({num(k.reduction_lower, 1)} to {num(k.reduction_upper, 1)})', TINY, INK, i == 0)
            if n:
                c.text(6, y, p, SMALL, INK, i == 0)
                c.text(138, y, count(k.people), SMALL, INK2, ha='right')
    c.save('change_and_groups', OUT)


def now_and_later():
    c = Canvas(214)
    t = tab('Scores now and later').set_index('values')
    kind = lambda name: t.loc[name].dropna(axis=1, how='all')
    # ---------------------------------------------------------------- a: the two scores of the same people
    side, y0 = 126, 38
    c.panel('a', 2, 10, 'The score now and two years later', '821 people')
    counts = (kind('current and later score').set_index(['current_mmse', 'later_mmse'])['count'], kind('current score').set_index('current_mmse')['count'], kind('later score').set_index('later_mmse')['count'])
    jointplot(c, 30, y0, side, counts, GRAY_D, GRAY_L, 'Current MMSE', 'MMSE two years later')
    # ---------------------------------------------------------------- b: change
    c.panel('b', 196, 10, 'Change over two years', 'the same people')
    d = kind('change, later minus current')
    n = np.array([FEW / 2 if k == '<5' else int(k) for k in d['count']], float)
    at = [{'-9 or less': -9, '5 or more': 5}.get(v, v) for v in d.change]
    f = Frame(c, 226, 356, y0, y0 + side, (-9.8, 5.8), (0, .34))
    for v in (0, .1, .2, .3):
        c.line(226, float(f.y(v)), 356, float(f.y(v)), INK2 if v == 0 else GRID, .6 if v == 0 else .5, z=1)
        c.text(222, float(f.y(v)), f'{round(100 * v)}%', SMALL, INK2, ha='right')
    wide = float(f.x(1) - f.x(0)) - 1.
    for v, share_ in zip(at, n / n.sum()):
        v, h = int(v), float(f.y(0) - f.y(share_))
        c.rect(float(f.x(v)) - wide / 2, float(f.y(0)) - h, wide, h, fc=ROSE if v <= -3 else GRAY_M, r=.6, z=2)
    for v, name in ((-9, '\u2264\u22129'), (-6, '\u22126'), (-3, '\u22123'), (0, '0'), (3, '3'), (5, '\u22655')):
        c.line(float(f.x(v)), y0 + side, float(f.x(v)), y0 + side + 2.4, INK2, .6)
        c.text(float(f.x(v)), y0 + side + 7.4, name, SMALL, INK2, ha='center')
    c.text(291, y0 + side + 16.6, 'Change in MMSE, points', FS, INK, ha='center')
    c.text(226 - 25, y0 + side / 2, 'Participants', FS, INK, ha='center', rotation=90)
    c.rect(230, y0 - 14.6, 5.2, 5.2, fc=ROSE, r=0.7, z=4)
    c.text(238, y0 - 12, 'lost 3 points or more', TINY, INK2)
    # ---------------------------------------------------------------- c: recognition of a loss in the three test sets
    c.panel('c', 380, 10, 'Loss of 3 points or more', '25 followed')
    q = tab('Loss of points')
    q = q[q.loss_points.eq('3 or more') & q.model.notna()]
    x0, x1, row = 440, W - 6, side / 3
    f = Frame(c, x0, x1, y0, y0 + side, (.54, .94), (0, 1))
    vgrid(c, f, (.6, .7, .8, .9), digits=1)
    c.text((x0 + x1) / 2, y0 + side + 16.6, 'Area under the curve', FS, INK, ha='center')
    for i, name in enumerate(('Internal test', 'AIBL', 'OASIS-3')):
        y, g = y0 + row * (i + .5), q[q.evaluation_set.eq(name)]
        v = g[g.followed.eq(25)].set_index('model')
        c.text(384, y - 3.6, name, SMALL, INK, True)
        c.text(384, y + 4.0, f"{v.people_with_loss.iloc[0]} of {v.people.iloc[0]}", TINY, INK2)
        x = float(f.x(one(g[g.model.eq('score_carried_forward')]).estimate))
        c.path([x, x], [y - 11, y + 11], GRAY_D, 1.2, 3, ls=(0, (1.2, 1.8)))
        for model, dy, fc, ec, size, tone in ((ANCH0, -4.6, 'white', ROSE, 3.8, ROSE_M), (ANCH, 4.6, ROSE, 'white', 4.6, ROSE)):
            r = v.loc[model]
            c.interval(float(f.x(r.lower)), y + dy, float(f.x(r.upper)), y + dy, tone)
            c.mark(float(f.x(r.estimate)), y + dy, 'o', fc, ec, size, .9 if fc == 'white' else .6)
    ky = y0 + side + 30
    x = c.key(390, ky, 'Anchored', 'o', ROSE) + 12
    c.path([x, x], [ky - 4, ky + 4], GRAY_D, 1.2, 3, ls=(0, (1.2, 1.8)))
    c.text(x + 5, ky, 'Current score alone', SMALL, INK2)
    c.key(390, ky + 9.4, 'Anchored without unpaired', 'o', 'white', ROSE, 3.8, .9)
    c.save('now_and_later', OUT)


FIGURES = {f.__name__: f for f in (no_followup, two_gains, what_helps, current_score, single_tasks, change_and_groups, now_and_later, where_followup_helps, error_by_size, each_task)}


def main():
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(FIGURES)
    if not set(names) <= set(FIGURES):
        sys.exit(f'figures: {" ".join(FIGURES)}')
    for name in names:
        FIGURES[name]()
        print('drawn', name, flush=True)


if __name__ == '__main__':
    main()
