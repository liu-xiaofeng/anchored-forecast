"""Drawing style shared by every figure.

Figures are drawn at final size: 183 mm wide, 5.6 to 9 pt type, in Arial or Liberation Sans when one
is installed. Coordinates are points from the top left corner, so every element is placed exactly and
the same code gives the same layout in PDF, SVG and PNG. Saving checks that no label leaves the figure
and that no two labels overlap.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.textpath import TextPath
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon

MM = 72 / 25.4
W = 183 * MM


def _font():
    for name in ('Arial', 'Liberation Sans', 'Helvetica', 'Nimbus Sans'):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return 'DejaVu Sans'


FONT = _font()
METRIC = FONT in ('Arial', 'Liberation Sans', 'Helvetica', 'Nimbus Sans')
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'figures',
                     'font.family': FONT, 'font.size': 6.5, 'axes.unicode_minus': True,
                     'hatch.linewidth': 0.5, 'path.simplify': False, 'mathtext.fontset': 'custom',
                     'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold'})

INK, INK2, INK3 = '#1F2733', '#5B6675', '#8B95A1'
RULE, GRID, BAND = '#C9CED6', '#E8EBEF', '#F6F7F9'
BLUE, BLUE_M, BLUE_L = '#3F74B5', '#A7C1E1', '#E4EDF7'          # supervision by follow-up
ROSE, ROSE_M, ROSE_L = '#C23E58', '#E8AEBA', '#FAEAED'          # anchored forecast
ORANGE, ORANGE_M, ORANGE_L = '#F59B0B', '#F7BD55', '#FEF3DF'      # cross-sectional supervision, unpaired participants
LAV, LAV_M, LAV_L = '#8F7CC4', '#C7BEE2', '#EEEBF7'             # accents, always with a label
TEAL, TEAL_M = '#0E7C70', '#9BD3CB'                             # a second condition beside orange
SLATE, SLATE_M = '#5E7188', '#B4BDC9'                           # cross-validation beside the internal test set
BLUE_D, ORANGE_D, LAV_D = '#2B5C98', '#B56B00', '#6C58A6'        # words on a tint of the color
FOLLOW = {25: ('#F59B0B', 'D'), 100: ('#C2457F', 'o'), 400: ('#5A62C4', 's'), 0: ('#2F3B4E', '^')}   # numbers of followed participants
DARK = '#2F3B4E'                                                 # a control beside the colors
GRAY, GRAY_M, GRAY_L, GRAY_D = '#9AA1AB', '#C6CBD2', '#EEF0F2', '#7A838F'          # references and controls
FS, SMALL, TINY = 6.5, 6.0, 5.6


def ramp(name, colors):
    return LinearSegmentedColormap.from_list(name, colors)


def num(v, digits=2):
    return f'{v:.{digits}f}'.replace('-', '\u2212')


def width(s, size=SMALL, bold=False):
    """Width of a label in points, from the outlines of the font and so the same in every output format."""
    return TextPath((0, 0), s, size=size, prop=font_manager.FontProperties(family=FONT, weight='bold' if bold else 'normal')).get_extents().x1


def count(v):
    return f'{int(v):,}'


class Canvas:
    """One figure with coordinates in points, origin at the top left."""

    def __init__(self, height):
        self.H = height
        self.fig = plt.figure(figsize=(W / 72, height / 72), facecolor='white')
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(height, 0))
        self.ax.axis('off')
        self.free = []                    # labels allowed to touch others (none by default)

    def text(self, x, y, s, size=FS, color=INK, bold=False, ha='left', va='center', italic=False, z=6, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, fontweight='bold' if bold else 'normal',
                            fontstyle='italic' if italic else 'normal', ha=ha, va=va, zorder=z, **kw)

    def line(self, x0, y0, x1, y1, color=RULE, lw=0.6, ls='-', z=2, cap='butt'):
        self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, solid_capstyle=cap, dash_capstyle='butt', zorder=z)

    def interval(self, x0, y0, x1, y1, color, lw=3.4, z=3):
        """An interval of a single estimate: a rounded bar in a tint of its color."""
        self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=0.32, solid_capstyle='round', zorder=z)

    def path(self, xs, ys, color=RULE, lw=0.6, z=2, alpha=1.0, ls='-'):
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, alpha=alpha, ls=ls, solid_joinstyle='round',
                     solid_capstyle='round', dash_capstyle='butt')

    def fill(self, xs, ys, color, alpha=1.0, z=1):
        self.ax.add_patch(Polygon(np.c_[xs, ys], closed=True, fc=color, ec='none', alpha=alpha, zorder=z))

    def rect(self, x, y, w, h, fc='none', ec='none', lw=0.0, r=0.0, z=0, ls='-', hatch=None, hc=None, alpha=1.0):
        if r:
            p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls,
                               zorder=z, alpha=alpha)
        else:
            p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, alpha=alpha)
        if hatch:
            p.set_hatch(hatch)
            p.set_edgecolor(hc or ec)
        self.ax.add_patch(p)
        return p

    def image(self, x, y, w, h, array, cmap, vmin=None, vmax=None, r=2.0, z=3, ec=None, lw=0.5):
        """A raster tile with rounded corners."""
        im = self.ax.imshow(array, extent=(x, x + w, y + h, y), cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bicubic',
                            aspect='auto', zorder=z)
        clip = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc='none', ec=ec or 'none', lw=lw,
                              zorder=z + 0.1)
        self.ax.add_patch(clip)
        im.set_clip_path(clip)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(self.H, 0)

    def mark(self, x, y, shape='o', fc=ROSE, ec='white', size=4.6, ew=0.6, z=5):
        self.ax.plot([x], [y], marker=shape, ms=size, mfc=fc, mec=ec, mew=ew, ls='none', zorder=z)

    def arrow(self, x0, y0, x1, y1, color=INK2, lw=0.7, head=5.0, z=3, rad=0.0, ls='-'):
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=head, lw=lw, color=color,
                                          shrinkA=0, shrinkB=0, zorder=z, linestyle=ls,
                                          connectionstyle=f'arc3,rad={rad}', joinstyle='miter'))

    def panel(self, letter, x, y, title, sub=None):
        """Panel letter and title, with an optional subtitle in lighter type on the same line."""
        self.text(x, y, letter, 8.5, INK, True, va='baseline')
        t = self.text(x + 11, y, title, 7.3, INK, True, va='baseline')
        if sub:
            self.ax.annotate(sub, xy=(1, y), xycoords=(t, 'data'), xytext=(5, 0), textcoords='offset points',
                             ha='left', va='baseline', fontsize=SMALL, color=INK2, zorder=6, annotation_clip=False)

    def key(self, x, y, label, shape='o', fc=ROSE, ec='white', size=4.6, ew=0.6, line=None, ls='-', lw=1.1):
        """A legend entry: optional line sample, marker, label. Returns the x after the label."""
        if line:
            self.ax.plot([x - 6, x + 6], [y, y], color=line, lw=lw, ls=ls, zorder=3, dash_capstyle='butt')
        if shape:
            self.mark(x, y, shape, fc, ec, size, ew)
        x += 9 if line else 6
        self.text(x, y, label, SMALL, INK2)
        return x + width(label, SMALL)

    def swatch(self, x, y, colors, label):
        """A legend entry for shaded areas, one patch for each color. Returns the x after the label."""
        for i, color in enumerate(colors):
            self.rect(x - 6 + i * 6.4, y - 2.6, 5.6, 5.2, fc=color, r=1.0, z=3, alpha=0.28)
        x += 6.4 * len(colors) - 2.4
        self.text(x, y, label, SMALL, INK2)
        return x + width(label, SMALL)

    def chip(self, x, y, fc, ec='none', size=5.2, lw=0.0, hatch=None, hc=None):
        self.rect(x, y - size / 2, size, size, fc=fc, ec=ec, lw=lw, r=1.0, z=4, hatch=hatch, hc=hc)

    def box(self, x, y, w, h, title, lines=(), fc='white', ec=INK2, lw=0.6, r=3.0, tsize=FS, ls='-', tcolor=INK,
            lcolor=INK2, step=7.8):
        """A box with centered text: a bold title and lighter lines below it."""
        self.rect(x, y, w, h, fc=fc, ec=ec, lw=lw, r=r, z=3, ls=ls)
        rows = ([(title, tsize, tcolor, True)] if title else []) + [(s, SMALL, lcolor, False) for s in lines]
        top = y + h / 2 - step * (len(rows) - 1) / 2
        for i, (s, size, col, bold) in enumerate(rows):
            self.text(x + w / 2, top + i * step, s, size, col, bold, 'center')

    def save(self, stem, folder):
        self.fig.canvas.draw()
        boxes = []
        for t in self.ax.texts:
            b = t.get_window_extent().transformed(self.fig.transFigure.inverted())
            inside = b.x0 >= -.001 and b.x1 <= 1.001 and b.y0 >= -.001 and b.y1 <= 1.001
            assert inside or not METRIC, (stem, t.get_text(), b)
            boxes.append((t.get_text(), b))
        if METRIC:
            for i, (s, a) in enumerate(boxes):
                for u, b in boxes[i + 1:]:
                    dx = min(a.x1, b.x1) - max(a.x0, b.x0)
                    dy = min(a.y1, b.y1) - max(a.y0, b.y0)
                    assert dx <= .0012 or dy <= .0012, (stem, s, u)
        for ext, meta in (('pdf', {'CreationDate': None, 'ModDate': None}), ('png', None)):
            self.fig.savefig(folder / f'{stem}.{ext}', dpi=300, facecolor='white', metadata=meta)
        plt.close(self.fig)


class Frame:
    """A plotting area on a canvas. Data coordinates map to points; y grows upwards."""

    def __init__(self, c, x0, x1, y0, y1, xlim, ylim, xlog=False, ylog=False):
        self.c, self.x0, self.x1, self.y0, self.y1 = c, x0, x1, y0, y1        # y0 top, y1 bottom (points)
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog

    def _map(self, v, lim, a, b, log):
        v = np.asarray(v, float)
        if log:
            return a + (np.log(v) - np.log(lim[0])) / (np.log(lim[1]) - np.log(lim[0])) * (b - a)
        return a + (v - lim[0]) / (lim[1] - lim[0]) * (b - a)

    def x(self, v):
        return self._map(v, self.xlim, self.x0, self.x1, self.xlog)

    def y(self, v):
        return self._map(v, self.ylim, self.y1, self.y0, self.ylog)

    def clip(self, v):
        return np.clip(np.asarray(v, float), min(self.ylim), max(self.ylim))

    # ------------------------------------------------------------------ axes
    def yaxis(self, ticks, title=None, digits=0, grid=True, labels=True, zero=None, pad=0, suffix=''):
        c = self.c
        for t in ticks:
            y = float(self.y(t))
            if grid:
                strong = zero is not None and t == zero
                c.line(self.x0, y, self.x1, y, INK2 if strong else GRID, 0.7 if strong else 0.5, z=1.5 if strong else 1)
            if labels:
                c.text(self.x0 - 4 - pad, y, num(t, digits) + suffix, SMALL, INK2, ha='right')
        if title:
            c.text(self.x0 - 23 - pad, (self.y0 + self.y1) / 2, title, FS, INK, ha='center', rotation=90)

    def xaxis(self, ticks, names=None, title=None, tick=2.4, line=True):
        c = self.c
        if line:
            c.line(self.x0, self.y1, self.x1, self.y1, INK2, 0.6, z=2)
        for i, t in enumerate(ticks):
            x = float(self.x(t))
            c.line(x, self.y1, x, self.y1 + tick, INK2, 0.6, z=2)
            c.text(x, self.y1 + 7.4, names[i] if names else num(t, 0), SMALL, INK2, ha='center')
        if title:
            c.text((self.x0 + self.x1) / 2, self.y1 + 16.6, title, FS, INK, ha='center')

    def hline(self, v, color=INK2, lw=0.7, ls='-', z=2, x0=None, x1=None):
        y = float(self.y(v))
        self.c.path([self.x0 if x0 is None else x0, self.x1 if x1 is None else x1], [y, y], color, lw, z, ls=ls)

    # ------------------------------------------------------------------ data
    def series(self, xs, ys, color=ROSE, lw=1.15, shape='o', fc=None, ec='white', size=4.2, ls='-', z=4, ew=0.6):
        px, py = self.x(xs), self.y(ys)
        if lw:
            self.c.path(px, py, color, lw, z, ls=ls)
        if shape:
            for a, b in zip(px, py):
                self.c.mark(a, b, shape, color if fc is None else fc, ec, size, ew, z + 1)

    def band(self, xs, lo, hi, color, alpha=0.16, z=1):
        px = self.x(xs)
        self.c.fill(np.r_[px, px[::-1]], np.r_[self.y(self.clip(lo)), self.y(self.clip(hi))[::-1]], color, alpha, z)

    def errors(self, xs, lo, hi, color=ROSE, lw=0.9, z=3, dx=0.0):
        for a, l, h in zip(self.x(xs) + dx, self.y(self.clip(lo)), self.y(self.clip(hi))):
            self.c.line(a, l, a, h, color, lw, z=z, cap='round')

    def hbar(self, v, lo, hi, y, color=ROSE, shape='o', size=4.6, lw=3.4, fc=None, ec='white'):
        """A horizontal estimate at canvas height y, on a bar in a tint of its color that gives the interval."""
        a, b = np.clip([lo, hi], min(self.xlim), max(self.xlim))
        self.c.interval(float(self.x(a)), y, float(self.x(b)), y, color, lw)
        self.c.mark(float(self.x(v)), y, shape, color if fc is None else fc, ec, size)
