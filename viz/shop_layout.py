"""TinyShop layout, redrawn from the HW2 handout (p. 2, after Kim et al. 2023, Fig.).

Numbering follows the handout's Table 1 and route text, as every other figure does: Station 1
holds Machines 1-2 and Steps 1 and 6, Station 2 Machines 3-4 and Steps 2 and 5, Station 3
Machines 5-6 and Steps 4 and 7, Station 4 Machines 7-8 and Steps 3 and 8; the route is
1 -> 2 -> 4 -> 3 -> 2 -> 1 -> 3 -> 4. (The picture on p. 2 comes from the paper, whose labels
swap Stations 1 and 2 against Table 1.) Stations 1 and 3 break down, Stations 2 and 4 need
setups. Solid arrows are the first pass (Steps 1-4), dashed the re-entrant pass (Steps 5-8).

  python -m viz.shop_layout [--out results/diagrams/shop_layout]
"""
import argparse
import os

from viz import style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPAIR_RED, SETUP_AMBER = "#ec4647", "#f2a600"   # the repair and setup colours of the Gantt chart
BOX_FC, BOX_EC, MACH_FC = "#fafafa", "#7d848c", "#eeeeee"
W, H = 3.6, 3.0                                  # station box
STATIONS = {  # number: centre, steps, machines, kind
    1: ((5.4, 7.1), (1, 6), (1, 2), "Breakdowns"),
    2: ((12.0, 7.1), (2, 5), (3, 4), "Setups"),
    3: ((8.7, 2.3), (4, 7), (5, 6), "Breakdowns"),
    4: ((15.3, 2.3), (3, 8), (7, 8), "Setups"),
}
DASH = (0, (4.5, 3))


def box(s):
    (cx, cy), *_ = STATIONS[s]
    return cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2      # left, right, bottom, top


def draw(base):
    plt = style.setup()
    from matplotlib.patches import FancyBboxPatch, Circle
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-0.2, 20.6)
    ax.set_ylim(-0.4, 9.6)
    ax.set_aspect("equal")
    ax.axis("off")

    for s, ((cx, cy), steps, machines, kind) in STATIONS.items():
        l, r, b, t = box(s)
        ax.add_patch(FancyBboxPatch((l, b), W, H, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc=BOX_FC, ec=BOX_EC, lw=1.4, zorder=2))
        ax.text(l + 0.25, t - 0.42, f"Station {s}", ha="left", va="center", fontsize=11,
                fontweight="bold", color=style.INK, zorder=4)
        ax.text(l + 0.25, t - 0.88, f"Steps {steps[0]} and {steps[1]}", ha="left", va="center", fontsize=9.5,
                color=style.INK2, zorder=4)
        c = REPAIR_RED if kind == "Breakdowns" else SETUP_AMBER
        ax.text(r - 0.25, t, kind, ha="right", va="center", fontsize=9,                  # tab on the top edge
                color="white" if kind == "Breakdowns" else style.INK, fontweight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35", fc=c, ec="none"))
        for k, m in enumerate(machines):
            my = cy - 0.35 - k * 0.78
            ax.add_patch(FancyBboxPatch((l + 0.3, my - 0.3), W - 0.6, 0.6, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc=MACH_FC, ec="#b5bac0", lw=0.9, zorder=3))
            ax.text(cx, my, f"Machine {m}", ha="center", va="center", fontsize=9.5, color=style.INK, zorder=4)

    # arrivals and completed jobs
    ax.add_patch(FancyBboxPatch((0.0, 6.05), 2.3, 2.1, boxstyle="round,pad=0,rounding_size=0.35",
                                fc="white", ec=BOX_EC, lw=1.2, zorder=2))
    for k in range(4):
        x, y = 0.65 + (k % 2) * 1.0, 7.55 - (k // 2) * 0.85
        ax.add_patch(Circle((x, y), 0.3, fc="#dcdfe3", ec=style.INK2, lw=0.9, zorder=3))
        ax.text(x, y, str(k + 1), ha="center", va="center", fontsize=9, color=style.INK, zorder=4)
    ax.text(1.15, 5.7, "Jobs of 4 types", ha="center", va="center", fontsize=9.5, color=style.INK2)
    ax.add_patch(FancyBboxPatch((18.2, 1.45), 2.2, 1.7, boxstyle="round,pad=0,rounding_size=0.35",
                                fc="white", ec=BOX_EC, lw=1.2, zorder=2))
    ax.text(19.3, 2.3, "Completed\njobs", ha="center", va="center", fontsize=9.5, color=style.INK, zorder=3)

    def route(points, step, label_at, solid):
        xs, ys = zip(*points)
        ls = "-" if solid else DASH
        ax.plot(xs[:-1], ys[:-1], color=style.INK, lw=1.5, ls=ls, solid_capstyle="butt", zorder=1)
        ax.annotate("", xy=points[-1], xytext=points[-2], zorder=1,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=style.INK, lw=1.5,
                                    linestyle=ls, shrinkA=0, shrinkB=0))
        if step:
            ax.add_patch(Circle(label_at, 0.3, fc="white", ec=style.INK, lw=1.1, zorder=5))
            ax.text(*label_at, str(step), ha="center", va="center", fontsize=9, fontweight="bold",
                    color=style.INK, zorder=6)

    l1, r1, b1, t1 = box(1)
    l2, r2, b2, t2 = box(2)
    l3, r3, b3, t3 = box(3)
    l4, r4, b4, t4 = box(4)
    x2, x4 = STATIONS[2][0][0], STATIONS[4][0][0]
    route([(2.3, 7.1), (l1, 7.1)], 1, (2.85, 7.1), True)
    route([(r1, 7.75), (l2, 7.75)], 2, (8.7, 7.75), True)
    route([(r2, 7.1), (x4, 7.1), (x4, t4)], 3, (x4, 5.4), True)
    route([(l4, 2.9), (r3, 2.9)], 4, (12.0, 2.9), True)
    route([(l3 + 0.9, t3), (l3 + 0.9, 4.6), (x2, 4.6), (x2, b2)], 5, (9.9, 4.6), False)
    route([(l2, 6.45), (r1, 6.45)], 6, (8.7, 6.45), False)
    route([(STATIONS[1][0][0], b1), (STATIONS[1][0][0], 2.3), (l3, 2.3)], 7, (STATIONS[1][0][0], 3.9), False)
    route([(r3, 1.7), (l4, 1.7)], 8, (12.0, 1.7), False)
    route([(r4, 2.3), (18.2, 2.3)], None, None, False)

    from matplotlib.lines import Line2D
    keys = [Line2D([], [], color=style.INK, lw=1.5), Line2D([], [], color=style.INK, lw=1.5, ls=DASH)]
    ax.legend(keys, ["First pass, Steps 1–4", "Re-entrant pass, Steps 5–8"], loc="lower left",
              bbox_to_anchor=(0.0, 0.0), fontsize=9.5, handlelength=3.0, frameon=False)
    return style.save(fig, base)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "diagrams", "shop_layout"))
    args = ap.parse_args()
    print("saved", *draw(args.out))


if __name__ == "__main__":
    main()
