"""Shared look of the accuracy and speed figures (F2-F4, F7, F8), project_plan.md 5.1.

Real (PyDES) is dark grey and the dream (world model) one accent colour, on every slide.
The accent is violet, slot 7 of the dataviz reference palette: the Gantt chart (F1)
already uses blue, yellow and red for the machine states. A second series in the same
figure (the noisy ATCS trajectory) takes aqua, slot 3. The dataviz validator, all pairs
on white: violet / aqua pass (CVD dE 27.0, normal 33.7); aqua is below 3:1 against white,
so every aqua series carries a direct label. Dark grey is context, not a categorical
hue (CVD dE 26.7 against violet). Text is in the text inks, never the series colour. Figures are vector PDF (A4 landscape slides)
plus a PNG preview, with text at 9 pt or more at print size.
"""
import os

REAL = "#3d3d3d"          # PyDES
DREAM = "#6a4ce2"         # world model
SECOND = "#00b894"        # second dream series (noisy ATCS trajectory)
BASELINE = "#9c9c9c"      # naive predictors and reference lines
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def setup():
    """matplotlib with the shared style; returns pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 2.0,
        "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })
    return plt


POSTER_PT = (10, 12, 14, 16)     # the font sizes figure text may have on the poster (scripts/make_poster.py)


def poster():
    """The shared style at poster size: figures are drawn at the size they take on the slide and
    placed at 100%, so text is 10 pt, panel titles 12 pt, in Arial like the slides. Returns pyplot."""
    global LABEL_PT
    plt = setup()
    from matplotlib import font_manager
    for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf"):
        path = os.path.join("/mnt/c/Windows/Fonts", name)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "legend.title_fontsize": 10, "figure.titlesize": 12, "mathtext.fontset": "dejavusans",
    })
    LABEL_PT = 10.0
    return plt


def check_text(fig, allowed=POSTER_PT):
    """Stop if any visible text of the figure has a size outside `allowed` (pt, at 100%)."""
    import matplotlib.text
    fig.canvas.draw()
    bad = sorted({(round(t.get_fontsize(), 2), t.get_text()[:40]) for t in fig.findobj(matplotlib.text.Text)
                  if t.get_visible() and t.get_text().strip() and round(t.get_fontsize(), 2) not in allowed})
    if bad:
        raise SystemExit("figure text outside the poster sizes " + str(allowed) + ":\n"
                         + "\n".join(f"  {s} pt: {txt!r}" for s, txt in bad))


def _drawn_texts(fig):
    """The text artists a figure draws: figure texts, and per axes its texts, titles, axis labels,
    the tick labels inside the view and the legend."""
    yield from fig.texts
    for leg in fig.legends:
        yield from leg.get_texts()
        yield leg.get_title()
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        yield from ax.texts
        yield from (ax.title, ax._left_title, ax._right_title)
        for axis in (ax.xaxis, ax.yaxis):
            if ax.axison and axis.get_visible():                # axes used as a canvas draw no ticks
                yield axis.label
                for tick in axis._update_ticks():               # the ticks drawn: those inside the view
                    yield from (tick.label1, tick.label2)
        leg = ax.get_legend()
        if leg is not None:
            yield from leg.get_texts()
            yield leg.get_title()


def check_inside(fig, name="", tol_px=1.0):
    """Stop if any visible text of the figure reaches past its edges, where the saved image would cut
    it off."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    out = []
    for t in _drawn_texts(fig):
        if t.get_visible() and t.get_text().strip():
            b = t.get_window_extent(r)
            if b.x0 < -tol_px or b.y0 < -tol_px or b.x1 > W + tol_px or b.y1 > H + tol_px:
                out.append(f"  {t.get_text()[:40]!r}: x {b.x0 / fig.dpi:.2f}–{b.x1 / fig.dpi:.2f}, "
                           f"y {b.y0 / fig.dpi:.2f}–{b.y1 / fig.dpi:.2f} in")
    if out:
        raise SystemExit(f"{name}: figure text outside the {W / fig.dpi:.2f} x {H / fig.dpi:.2f} in figure:\n"
                         + "\n".join(out))


def save(fig, base):
    """Write base.pdf and base.png; returns both paths."""
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)
    return base + ".pdf", base + ".png"


LABEL_PT = 9.0            # direct labels: the 9 pt floor of project_plan.md 5.1


def end_label(ax, x, y, text, color, dy=0.0):
    """Direct label at the end of a line, in the text ink with a colour mark beside it."""
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                ha="left", color=INK2, fontsize=LABEL_PT)
    ax.plot([x], [y], marker="o", ms=4.5, color=color, zorder=5, clip_on=False)


def end_labels(ax, x, items):
    """end_label for several lines ending at x; items: (y, text, colour). Labels closer than
    one text line are pushed apart symmetrically (set the axis limits first)."""
    fig = ax.figure
    to_pt = 72.0 / fig.dpi
    ys = [ax.transData.transform((x, y))[1] * to_pt for y, _, _ in items]
    order = sorted(range(len(items)), key=lambda i: ys[i])
    gap = LABEL_PT * 1.2                                   # one line of 9 pt text
    pos = [ys[i] for i in order]
    for _ in range(len(pos)):                               # at most n passes to settle
        moved = False
        for k in range(1, len(pos)):
            short = gap - (pos[k] - pos[k - 1])
            if short > 1e-6:
                pos[k - 1] -= short / 2
                pos[k] += short / 2
                moved = True
        if not moved:
            break
    for k, i in enumerate(order):
        y, text, color = items[i]
        end_label(ax, x, y, text, color, dy=pos[k] - ys[i])
