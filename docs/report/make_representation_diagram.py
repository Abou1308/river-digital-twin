"""Draw the representation-model diagram for the report (docs/report/representation_model.png / .pdf).

Columns are abstraction levels, from raw sensor messages (left) to decisions (right).
Solid arrows: derived from / updates. Dashed: checked against (validation, not an input).

Usage: python docs/report/make_representation_diagram.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).with_name("representation_model")
W, H = 0.17, 0.095          # box size in axes units

# id: (x, y, title, detail, fill[, height])
STATIC, RAW, DER, HID, REG, DEC = "#eeeeee", "#dbe9f6", "#cfe3d4", "#f8e3b5", "#f3cfc6", "#e1d5ee"
BOX = {
    "river":   (0.09, 0.88, "River + Station", "Maas: Eijsden\nRijn: Lobith", STATIC),
    "reach":   (0.09, 0.66, "Reach", "to Keizersveer / Kampen\n(tested, validation only)", STATIC),
    "sensor":  (0.09, 0.46, "Sensor stream", "discharge 10 min\nturbidity 1 h, SPM 1 d", RAW),
    "lab":     (0.09, 0.18, "Lab sample", "5 metals, lutum,\norganic carbon", RAW),
    "health":  (0.29, 0.66, "Sensor health", "ok / silent /\nstuck / invalid", DER),
    "window":  (0.29, 0.46, "Input windows", "Q, turbidity 24 h + 7 d,\nSPM 7 d, season", DER),
    "sed":     (0.29, 0.18, "Sediment properties", "lutum, organic matter\n(median last 5 labs)", DER),
    "metal":   (0.50, 0.46, "Metal state", "joint log-normal, 5 metals\nKalman level a_t", HID),
    "cmp":     (0.50, 0.14, "Lab vs prediction", "error, interval hit,\nCUSUM statistic", HID),
    "quality": (0.71, 0.46, "Quality state", "P(4 water-bed classes)\nP(9 reuse uses), worst metal", REG),
    "advice":  (0.71, 0.80, "Sampling advice", "sample if < 70 % sure\nor 28 days since last", DEC),
    "alert":   (0.91, 0.49, "Alerts", "class change\n\ndrift (CUSUM)\n\nsensor problem", DEC, 0.74),
}
# (from, to, style, from side, to side); sides: l r t b
ARROWS = [
    ("river", "reach", "-", "b", "t"),
    ("sensor", "health", "-", "r", "l"), ("sensor", "window", "-", "r", "l"),
    ("lab", "sed", "-", "r", "l"), ("lab", "metal", "-", "t", "bl"),
    ("window", "metal", "-", "r", "l"), ("metal", "cmp", "-", "b", "t"),
    ("metal", "quality", "-", "r", "l"), ("sed", "quality", "-", "r", "b"),
    ("quality", "advice", "-", "t", "b"), ("quality", "alert", "-", "r", "l"),
    ("cmp", "alert", "-", "r", "l"), ("health", "alert", "-", "r", "l"),
]
LEVELS = [(0.09, "static +\nraw input"), (0.29, "derived\nfeatures"), (0.50, "hidden state\n(soft sensor)"),
          (0.71, "regulatory\nabstraction"), (0.91, "outputs")]


def anchor(k, side, toward_y=None):
    x, y = BOX[k][:2]
    h = BOX[k][5] if len(BOX[k]) > 5 else H
    if side in "lr":
        yy = y if toward_y is None or h == H else toward_y   # tall box: arrive level
        return (x + (W / 2 if side == "r" else -W / 2), yy)
    dx = -W / 3 if side == "bl" else 0.0                       # "bl": bottom, left of centre
    return (x + dx, y + (h / 2 if side == "t" else -h / 2))


fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(0, 1), ax.set_ylim(-0.08, 1.02), ax.axis("off")
for x, label in LEVELS:
    ax.text(x, 1.0, label, ha="center", va="top", fontsize=9, color="#555555", style="italic")
for x in (0.19, 0.395, 0.605, 0.81):
    ax.plot([x, x], [0.04, 0.93], color="#cccccc", lw=0.8, ls=":")


for a, b, style, fa, ta in ARROWS:
    sa = anchor(a, fa)
    sb = anchor(b, ta, toward_y=sa[1])
    ax.add_patch(FancyArrowPatch(sa, sb, arrowstyle="-|>", mutation_scale=11, lw=1.1, ls=style,
                                 color="#333333", shrinkA=2, shrinkB=2))
# lab result is compared with the prediction made without it: dashed, curving under the sediment box
ax.add_patch(FancyArrowPatch(anchor("lab", "b"), anchor("cmp", "b"), arrowstyle="-|>", mutation_scale=11,
                             lw=1.1, ls="--", color="#333333", connectionstyle="arc3,rad=0.18"))
for x, y, title, detail, fill, *rest in BOX.values():
    h = rest[0] if rest else H
    ax.add_patch(FancyBboxPatch((x - W / 2, y - h / 2), W, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fill, ec="#444444", lw=0.9))
    ty = y + h / 2 - 0.035 if rest else y + 0.022
    ax.text(x, ty, title, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(x, (y - 0.03) if rest else (y - 0.018), detail, ha="center", va="center", fontsize=7.3 if not rest else 8.5,
            linespacing=1.15)

ax.text(0.5, -0.075, "solid: derived from / updates      dashed: checked against (validation, not an input)",
        ha="center", va="bottom", fontsize=8, color="#555555")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=160)
print("wrote", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))
