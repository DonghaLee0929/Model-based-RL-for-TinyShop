"""Shared look of the figures: colours, text sizes and saving.

Real (PyDES) is dark grey and the dream (world model) one accent colour, in every figure.
The accent is violet, slot 7 of the dataviz reference palette: the Gantt chart
already uses blue, yellow and red for the machine states. A second series in the same
figure (DreamerV3 in the ablation) takes aqua, slot 3. The dataviz validator, all pairs
on white: violet / aqua pass (CVD dE 27.0, normal 33.7); aqua is below 3:1 against white,
so every aqua series carries a direct label. Dark grey is context, not a categorical
hue (CVD dE 26.7 against violet). Text is in the text inks, never the series colour. Figures are vector PDF
plus a PNG preview, with text at 9 pt or more at print size.
"""
import os

REAL = "#3d3d3d"          # PyDES
DREAM = "#6a4ce2"         # world model
SECOND = "#00b894"        # second series (DreamerV3 in the ablation)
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


def save(fig, base):
    """Write base.pdf and base.png; returns both paths."""
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)
    return base + ".pdf", base + ".png"


LABEL_PT = 9.0            # direct labels: the 9 pt floor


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
