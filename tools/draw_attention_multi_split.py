"""Draw the multi-head attention figure the way the notebook code does it:
one 128 -> 128 projection each for Q, K, V, then a split into 4 slices of 32 (one per head).

Usage:  python tools/draw_attention_multi_split.py  ->  images/attention_multi_split.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = "Segoe UI"
rng = np.random.default_rng(3)

HEAD_FILL = ["#fbd38d", "#bee3f8", "#c6f6d5", "#fed7e2"]   # head 1..4 (same colours as before)
HEAD_EDGE = ["#dd8a00", "#2b6cb0", "#2f855a", "#c53060"]
DARK = "#333333"
ACCENT = "#b7791f"

fig = plt.figure(figsize=(26, 14.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 26)
ax.set_ylim(0, 14.5)
ax.axis("off")


def box(x, y, w, h, text, fill, edge=DARK, fs=15, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fill, ec=edge, lw=2.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color="black")


def arrow(x0, y0, x1, y1, color=DARK, lw=2.2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=18,
                                shrinkA=0, shrinkB=0))


def grid(x, y, w, h, values, cmap, rows, cols, numbers=False):
    cw, ch = w / cols, h / rows
    norm = plt.Normalize(values.min() - 0.1, values.max())
    for r in range(rows):
        for c in range(cols):
            v = values[r, c]
            ax.add_patch(Rectangle((x + c * cw, y + h - (r + 1) * ch), cw, ch,
                                   fc=plt.get_cmap(cmap)(norm(v)), ec="#555555", lw=0.8))
            if numbers:
                ax.text(x + (c + 0.5) * cw, y + h - (r + 0.5) * ch, f".{int(round(v * 100)):02d}",
                        ha="center", va="center", fontsize=11.5)


# ---- title -------------------------------------------------------------------------------
ax.text(13, 14.0, "Multi-head attention, as the notebook code does it: one big projection, then split into 4 heads",
        ha="center", va="center", fontsize=24, weight="bold")

# ---- input X -----------------------------------------------------------------------------
words = ["the", "girl", "reads", "books"]
xx, xy, xw, xh = 0.75, 5.4, 0.9, 2.6
grid(xx, xy, xw, xh, rng.random((4, 4)), "Blues", 4, 4)
for i, wd in enumerate(words):
    ax.text(xx - 0.12, xy + xh - (i + 0.5) * xh / 4, wd, ha="right", va="center", fontsize=15)
ax.text(xx + xw / 2, xy - 0.45, "X\n4 words × 128", ha="center", va="center", fontsize=15)

# ---- three projections 128 -> 128 --------------------------------------------------------
proj_y = [10.2, 6.1, 2.0]        # bottoms of W_Q, W_K, W_V boxes
proj_names = ["Q", "K", "V"]
px, pw, ph = 2.6, 2.2, 1.3
for name, y in zip(proj_names, proj_y):
    arrow(xx + xw + 0.1, xy + xh / 2, px - 0.05, y + ph / 2)
    box(px, y, pw, ph, f"× W_{name}\none layer, 128 → 128", "#edf2f7", fs=15)

# ---- Q, K, V matrices (4 x 128), coloured by the slice that goes to each head -------------
mx, mw, mh = 5.6, 3.2, 1.3        # 4 rows x 8 cells, 2 cells per head slice
for name, y in zip(proj_names, proj_y):
    arrow(px + pw + 0.05, y + ph / 2, mx - 0.08, y + ph / 2)
    cw, chh = mw / 8, mh / 4
    for r in range(4):
        for c in range(8):
            h = c // 2
            shade = 0.55 + 0.45 * rng.random()
            base = np.array(matplotlib.colors.to_rgb(HEAD_FILL[h]))
            col = 1 - (1 - base) * (0.6 + shade)
            ax.add_patch(Rectangle((mx + c * cw, y + mh - (r + 1) * chh), cw, chh,
                                   fc=np.clip(col, 0, 1), ec="#666666", lw=0.7))
    for h in range(1, 4):   # thick lines between the slices
        ax.plot([mx + h * mw / 4] * 2, [y - 0.06, y + mh + 0.06], color=DARK, lw=2.6)
    ax.text(mx + mw / 2, y + mh + 0.32, f"{name}  (4 × 128)", ha="center", va="center", fontsize=16, weight="bold")
    for h in range(4):
        ax.text(mx + (h + 0.5) * mw / 4, y - 0.28, "32", ha="center", va="center", fontsize=12,
                color=HEAD_EDGE[h], weight="bold")

ax.text(mx + mw / 2, 0.95, "split_heads: cut every row into 4 slices of 32\nslice h of Q, K and V goes to head h",
        ha="center", va="center", fontsize=14.5, color=ACCENT, style="italic")

# ---- the 4 heads ---------------------------------------------------------------------------
head_y = [11.05, 8.15, 5.25, 2.35]
hx, hw, hh = 10.6, 3.5, 1.45
gx, gw = 14.75, 1.55
examples = ["e.g. a head might follow the verb", "e.g. a head might follow the subject",
            "e.g. a head might look at the neighbour", "e.g. a head might look at itself"]
split_x = mx + mw + 0.55
ax.plot([split_x, split_x], [head_y[-1] + hh / 2, head_y[0] + hh / 2], color=DARK, lw=2.2)
for y in proj_y:
    ax.plot([mx + mw + 0.1, split_x], [y + mh / 2, y + mh / 2], color=DARK, lw=2.2)

for h, y in enumerate(head_y):
    arrow(split_x, y + hh / 2, hx - 0.05, y + hh / 2, color=HEAD_EDGE[h])
    box(hx, y, hw, hh, f"head {h + 1}:  Q{h + 1}, K{h + 1}, V{h + 1}  (4 × 32 each)\nsoftmax(Q{h + 1}·K{h + 1}ᵀ / √32) · V{h + 1}",
        HEAD_FILL[h], fs=14)
    arrow(hx + hw + 0.05, y + hh / 2, gx - 0.08, y + hh / 2)
    w = rng.random((4, 4)) ** 2 + 0.05
    w = w / w.sum(axis=1, keepdims=True)
    grid(gx, y, gw, hh, w, "YlOrBr", 4, 4, numbers=True)
    ax.text(gx + gw + 0.25, y + hh - 0.25, "its own weights (4 × 4)", ha="left", va="center", fontsize=13.5, color="#555555")
    ax.text(gx + gw + 0.25, y + 0.3, examples[h], ha="left", va="center", fontsize=13.5, color=ACCENT, style="italic")
    # output slice of this head
    ox = 20.2
    arrow(gx + gw + 0.25 + 3.0, y + hh / 2, ox - 0.08, y + hh / 2)
    for r in range(4):
        g = 0.35 + 0.5 * rng.random()
        ax.add_patch(Rectangle((ox, y + hh - (r + 1) * hh / 4), 0.35, hh / 4, fc=(g, g, g), ec="#555555", lw=0.8))
    ax.text(ox + 0.5, y + hh / 2, f"out {h + 1}\n4 × 32", ha="left", va="center", fontsize=14)
    arrow(ox + 1.45, y + hh / 2, 21.95, y + hh / 2, color="#888888", lw=1.8)

# ---- concat, W_O, output -------------------------------------------------------------------
cx, cw_ = 22.0, 0.8
ax.add_patch(FancyBboxPatch((cx, head_y[-1] - 0.1), cw_, head_y[0] + hh + 0.2 - head_y[-1],
                            boxstyle="round,pad=0.02,rounding_size=0.15", fc="#edf2f7", ec=DARK, lw=2.2))
ax.text(cx + cw_ / 2, (head_y[0] + hh + head_y[-1]) / 2, "join side by side (concat):  4 × (4×32) = 4 × 128",
        rotation=90, ha="center", va="center", fontsize=15)
mid = (head_y[0] + hh + head_y[-1]) / 2
arrow(cx + cw_ + 0.05, mid, 23.35, mid)
box(23.4, mid - 0.7, 1.5, 1.4, "× W_O\n128 → 128", "#e9d8fd", fs=15, bold=True)
arrow(24.15, mid + 0.75, 24.15, mid + 1.7)
ax.text(24.15, mid + 2.15, "output\n4 × 128", ha="center", va="center", fontsize=16)
ax.text(24.15, mid - 1.15, "mix the\nheads", ha="center", va="center", fontsize=14, color="#555555")

# ---- footer ------------------------------------------------------------------------------
ax.add_patch(FancyBboxPatch((0.4, 0.05), 25.2, 0.55, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="#f7f7f7", ec="#aaaaaa", lw=1.2, ls=":"))
ax.text(13, 0.33, "Same maths as 4 separate 128 → 32 layers per head: slice h of the big W_Q is head h's own W_Q.  "
        "d_model = 128, 4 heads  →  128 / 4 = 32 numbers per head.  What each head learns is not chosen by us.",
        ha="center", va="center", fontsize=14.5)

fig.savefig("images/attention_multi_split.png", dpi=173, facecolor="white")
print("saved images/attention_multi_split.png")
