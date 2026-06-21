"""Fig 1 — CA neighbourhood + availability-rule diagram (reviewer-requested).

Left: the von Neumann (4-edge) neighbourhood. Right: the two availability rules on a small scene,
using the SAME colours as the building renders (core gray, hall light-gray, units blue). An empty cell
is marked:
  - GREEN border = available for hall OR built-up (it has a core/hall neighbour);
  - ORANGE border = available for built-up only (no core/hall neighbour, but adjacent to a non-full unit).
The scene is hand-laid so the figure is clean and legible; the markings follow the env rules exactly.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow

OUT = os.path.join("experiments", "results", "figures", "fig_ca_rules.png")
CORE = (0.5, 0.5, 0.5)
HALL = (0.7, 0.78, 0.76)
BUILTUP = (0.30, 0.36, 0.78)
GREEN = "#2ca02c"
ORANGE = "#ff7f0e"

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 11})


def cell(ax, r, c, face, edge="0.4", lw=1.0, text=None, tcolor="k", tsize=9):
    ax.add_patch(Rectangle((c, r), 1, 1, facecolor=face, edgecolor=edge, linewidth=lw))
    if text:
        ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", color=tcolor, fontsize=tsize, fontweight="bold")


fig, (axn, axr) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.7]})

# ---------- Left: von Neumann neighbourhood ----------
for r in range(3):
    for c in range(3):
        axn.add_patch(Rectangle((c, r), 1, 1, facecolor="white", edgecolor="0.6"))
cell(axn, 1, 1, "0.8", text="cell")          # center
for (r, c) in [(2, 1), (0, 1), (1, 0), (1, 2)]:
    cell(axn, r, c, (0.80, 0.86, 0.95), text="n")  # 4 edge neighbours
axn.set_xlim(-0.2, 3.2); axn.set_ylim(-0.2, 3.2); axn.set_aspect("equal"); axn.axis("off")
axn.set_title("Von Neumann neighbourhood\n(the 4 edge-adjacent cells)", fontsize=12)

# ---------- Right: availability-rule scene ----------
core = {(2, 2), (2, 3), (3, 2), (3, 3)}
hall = {(4, 2), (4, 3)}
builtup = {(2, 4), (2, 5)}
green = {(1, 2), (1, 3), (2, 1), (3, 1), (4, 1), (5, 2), (5, 3), (3, 4), (4, 4)}
orange = {(1, 4), (1, 5), (2, 6), (3, 5)}

for r in range(6):
    for c in range(7):
        p = (r, c)
        if p in core:
            cell(axr, r, c, CORE, text="C", tcolor="white")
        elif p in hall:
            cell(axr, r, c, HALL, text="H")
        elif p in builtup:
            cell(axr, r, c, BUILTUP, text="U", tcolor="white")
        elif p in green:
            cell(axr, r, c, "white", edge=GREEN, lw=2.6, text="H/B", tcolor=GREEN, tsize=8)
        elif p in orange:
            cell(axr, r, c, "white", edge=ORANGE, lw=2.6, text="B", tcolor=ORANGE)
        else:
            cell(axr, r, c, "white", edge="0.85")
axr.set_xlim(-0.1, 7.1); axr.set_ylim(-0.1, 6.1); axr.set_aspect("equal"); axr.axis("off")
axr.set_title("Cell-availability rules", fontsize=12)

# legend
handles = [
    Rectangle((0, 0), 1, 1, facecolor=CORE, label="Core (vertical circulation)"),
    Rectangle((0, 0), 1, 1, facecolor=HALL, label="Hall (horizontal circulation)"),
    Rectangle((0, 0), 1, 1, facecolor=BUILTUP, label="Built-up (housing unit)"),
    Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GREEN, linewidth=2.4,
              label="Empty: available for HALL or BUILT-UP\n(≥1 core/hall neighbour)"),
    Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=ORANGE, linewidth=2.4,
              label="Empty: available for BUILT-UP only\n(adjacent to a non-full unit)"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Cellular-automata constraint layer: neighbourhood and cell-availability rules", fontsize=14)
fig.tight_layout(rect=[0, 0.10, 1, 0.95])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
plt.close(fig)
print(f"wrote {OUT}")
