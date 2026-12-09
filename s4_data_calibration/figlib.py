"""Shared drawing helpers for Figs. 1-6 (matplotlib only; no image generation)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

# Okabe-Ito colour-blind-safe palette
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", verm="#D55E00", purple="#CC79A7", black="#000000", grey="#999999")
def tint(hex_, a=0.18):
    h = hex_.lstrip("#"); r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(255 - (255 - c) * a) for c in (r, g, b))

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.0})
FS = 7.5   # final-size body text (>= 7 pt)
W_IN = 6.69  # 17 cm full text width

def canvas(h_in, xmax=100, ymax=60):
    fig = plt.figure(figsize=(W_IN, h_in))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")
    return fig, ax

def box(ax, x, y, w, h, text="", fc="white", ec="black", ls="-", lw=1.0, fs=FS, bold=False,
        ha="center", va="center", r=0.8, title=None, tfs=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, ls=ls, lw=lw))
    if title:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=tfs or FS + 0.5, weight="bold")
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ty = y + h / 2 if va == "center" else y + h - (4.2 if title else 1.4)
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=fs, weight="bold" if bold else "normal", linespacing=1.25)
    return (x, y, w, h)

def diamond(ax, cx, cy, w, h, text, fc="white", ec="black", fs=FS):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=fc, ec=ec, lw=1.0))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.15)

def arrow(ax, p1, p2, label=None, ls="-", color="black", lw=1.0, fs=FS - 0.5, lpos=0.5, loff=(0, 1.0),
          cs="arc3,rad=0", ha="center", style="-|>", ms=9):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms, lw=lw, ls=ls, color=color,
                                 connectionstyle=cs, shrinkA=0, shrinkB=0))
    if label:
        lx = p1[0] + (p2[0] - p1[0]) * lpos + loff[0]; ly = p1[1] + (p2[1] - p1[1]) * lpos + loff[1]
        ax.text(lx, ly, label, ha=ha, va="bottom", fontsize=fs, style="italic", color=color,
                bbox=dict(fc="white", ec="none", pad=0.4))

def poly_arrow(ax, pts, label=None, ls="-", color="black", lw=1.0, fs=FS - 0.5, li=0, loff=(0, 0.8), ha="center"):
    xs, ys = zip(*pts[:-1]); ax.plot(xs + (pts[-1][0],), ys + (pts[-1][1],), alpha=0)  # keep limits
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], ls=ls, color=color, lw=lw)
    if label:
        a, b = pts[li], pts[li + 1]
        ax.text((a[0] + b[0]) / 2 + loff[0], (a[1] + b[1]) / 2 + loff[1], label, ha=ha, va="bottom",
                fontsize=fs, style="italic", color=color, bbox=dict(fc="white", ec="none", pad=0.4))

def save(fig, outdir, name):
    fig.savefig(f"{outdir}/{name}.pdf"); fig.savefig(f"{outdir}/{name}.png", dpi=300); plt.close(fig)
