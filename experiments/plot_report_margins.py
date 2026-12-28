"""Figure for docs/REPORT.md: TallyHearts's margin over each external opponent, with 95% CIs.
Values are copied from the report's tables (sources: docs/RESEARCH_LOG.md and the December follow-up rows)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE = "#191919", "#666666", "#e3e3e3", "#257de0"
groups = [
    ("", [
        ("xinxin, published settings, all 14 seatings", "1,000 deals", 0.776, 0.642, 0.910),
        ("OpenSpiel ISMCTS, stock", "500 deals", 2.132, 1.854, 2.415),
        ("ISMCTS + rulebook, tuned, about 4x compute", "500 deals", 1.104, 0.805, 1.398),
        ("ISMCTS + rulebook, tuned, equal compute", "500 deals", 1.569, 1.287, 1.859),
        ("ISMCTS + rulebook rollout, stock exploration", "200 deals", 0.772, 0.273, 1.258),
        ("ISMCTS + rulebook rollout and prior, stock exploration", "200 deals", 0.647, 0.167, 1.120),
    ]),
]
fig, ax = plt.subplots(figsize=(10.5, 3.3), dpi=200)
y, ticks, labels = 0.0, [], []
for title, rows in groups:
    for name, n, m, lo, hi in rows:
        ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=3)
        ax.plot([m], [y], "o", ms=7.5, color=BLUE, mec="white", mew=1.6, zorder=4)
        ax.text(-0.01, y, f"{name}   ", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9, color=INK)
        ax.text(1.01, y, f"{m:+.2f}  ({lo:+.2f} to {hi:+.2f})   {n}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8.6, color=INK2)
        y += 1
    y += 0.5
ax.axvline(0, color=INK, lw=1, zorder=2)
ax.set_ylim(y - 1.0, -0.7)
ax.set_xlim(-0.25, 2.75)
ax.set_yticks([])
ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
ax.set_axisbelow(True)
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="x", colors=INK2, labelsize=8.5, length=0)
ax.set_xlabel("Margin in points per hand (opponents' average per seat minus TallyHearts's).\nRight of zero: TallyHearts ahead. Bars are 95% intervals.",
              fontsize=8.6, color=INK2, labelpad=8)
fig.subplots_adjust(left=0.40, right=0.74, top=0.97, bottom=0.22)
fig.savefig("docs/figures/report_margins.png", facecolor="white")
