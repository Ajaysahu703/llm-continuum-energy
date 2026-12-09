import sys; sys.path.insert(0, sys.argv[1]); from figlib import *
OUT = sys.argv[2]

# ---------- Fig. 3 Taxonomy matrix ----------
rows = [  # family, technique, used, tiers(E,F,C), timescale(R,I,O), evidence in this study
 ("Model compression", "Quantisation (precision)", True, "EFC", "RO", "reported + modelled"),
 ("Model compression", "Pruning", False, "EFC", "O", ""),
 ("Model compression", "Distillation", False, "EFC", "O", ""),
 ("Inference-time", "Model tier / cascade routing", True, "EFC", "R", "reported + modelled"),
 ("Inference-time", "Token budget", True, "EFC", "R", "modelled"),
 ("Inference-time", "Batching", True, "FC", "RI", "reported + modelled"),
 ("Inference-time", "KV-cache reuse", False, "FC", "R", ""),
 ("Inference-time", "Early exit", False, "E", "R", ""),
 ("Inference-time", "Speculative decoding", False, "FC", "R", ""),
 ("System", "Offloading / placement", True, "EFC", "R", "simulated"),
 ("System", "Autoscaling", False, "FC", "I", ""),
 ("System", "Consolidation", False, "C", "I", ""),
 ("Carbon", "Temporal shifting (deferral)", True, "FC", "RI", "simulated"),
 ("Carbon", "Spatial shifting (tier choice)", True, "EFC", "R", "simulated"),
]
fig, ax = canvas(4.0, 100, 64)
y_top = 56; rh = 3.5
xc = dict(fam=1, tech=17, E=47, F=53, C=59, R=67, I=73, O=79, ev=85)
hdr_y = y_top + 1.0
ax.text(xc["fam"], hdr_y + 3.4, "Technique family", fontsize=FS, weight="bold", va="bottom")
ax.text(xc["tech"], hdr_y + 3.4, "Technique", fontsize=FS, weight="bold", va="bottom")
ax.text(53, hdr_y + 3.4, "Tier", fontsize=FS, weight="bold", ha="center", va="bottom")
ax.text(73, hdr_y + 3.4, "Decision timescale", fontsize=FS, weight="bold", ha="center", va="bottom")
ax.text(92, hdr_y + 0.2, "Evidence type\n(this study)", fontsize=FS, weight="bold", ha="center", va="bottom")
for k, t in zip("EFCRIO", ["Edge", "Fog", "Cloud", "Request", "Interval", "Offline"]):
    ax.text(xc[k], hdr_y, t, fontsize=FS - 0.5, ha="center", va="bottom")
ax.plot([0.5, 99.5], [y_top + 0.6] * 2, color="black", lw=1)
prev = None
for i, (fam, tech, used, tiers, ts, ev) in enumerate(rows):
    y = y_top - (i + 1) * rh
    if used:
        ax.add_patch(FancyBboxPatch((16.5, y + 0.25), 83, rh - 0.5, boxstyle="round,pad=0,rounding_size=0.5",
                                    fc=tint(OI["orange"], .28), ec=OI["orange"], lw=1))
    if fam != prev:
        ax.text(xc["fam"], y + rh / 2, fam, fontsize=FS, weight="bold", va="center")
        if prev: ax.plot([0.5, 99.5], [y + rh] * 2, color=OI["grey"], lw=0.8)
        prev = fam
    ax.text(xc["tech"], y + rh / 2, tech, fontsize=FS, va="center",
            weight="bold" if used else "normal")
    for k in "EFC":
        ax.plot(xc[k], y + rh / 2, marker="s" if k in tiers else "s", ms=5.5,
                mfc=OI["blue"] if k in tiers else "white", mec=OI["blue"] if k in tiers else OI["grey"], mew=1)
    for k in "RIO":
        ax.plot(xc[k], y + rh / 2, marker="o", ms=5.5,
                mfc=OI["verm"] if k in ts else "white", mec=OI["verm"] if k in ts else OI["grey"], mew=1)
    ax.text(92, y + rh / 2, ev if ev else "–", fontsize=FS - 0.3, ha="center", va="center")
yb = y_top - (len(rows) + 1) * rh + 0.6
ax.plot([0.5, 99.5], [yb + 0.6 + 0.0] * 2, color="black", lw=1)
ax.text(1, yb - 1.4, "Shaded bold rows: technique used by the framework.   Filled square: tier where the technique applies.   "
        "Filled circle: timescale at which it is decided.", fontsize=FS - 0.8, va="top")
save(fig, OUT, "Fig3_taxonomy")

# ---------- Fig. 4 Layered architecture ----------
fig, ax = canvas(4.3, 100, 70)
layers = [
 ("L1 Context sensing", OI["sky"], ["Request parser", "Load and queue\nmonitor", "Device and tier\ntelemetry", "Carbon-intensity\nfeed I(t)"]),
 ("L2 Prediction", OI["green"], ["Output-length\nquantile predictor", "Latency estimator\n(TTFT, TPOT)", "Energy estimator\n(prefill / decode)"]),
 ("L3 Decision", OI["orange"], ["Constrained\noptimiser (Lagrangian)", "Deferral scheduler\n(carbon forecast)", "Safe-exploration\nbandit"]),
 ("L4 Execution", OI["blue"], ["Model tiers and\nprecisions per tier", "Batcher", "Router (edge /\nfog / cloud)"]),
 ("L5 Accounting and adaptation", OI["purple"], ["Energy ledger", "Carbon and SCI\ncalculator", "Drift monitor", "Retraining and\nmultiplier update"]),
]
lh, gap, x0, lw_ = 10.5, 3.2, 4, 73
ytop = 68
iface = ["x$_r$, queue, u, B, I(t)", r"$n_{out}$ quantiles; $\hat{E}$, $\hat{C}$, $\hat{L}$, $\hat{Q}$ per option", "chosen option a* or defer d", "measured time, tokens; modelled E"]
for i, (name, c, mods) in enumerate(layers):
    y = ytop - (i + 1) * lh - i * gap
    box(ax, x0, y, lw_, lh, fc=tint(c), ec=c, lw=1.2)
    ax.text(x0 + 1.2, y + lh - 1.2, name, fontsize=FS + 0.3, weight="bold", va="top")
    n = len(mods); mw = (lw_ - 4 - (n - 1) * 2) / n
    for j, m in enumerate(mods):
        box(ax, x0 + 2 + j * (mw + 2), y + 0.9, mw, lh - 4.3, m, fc="white", ec=c, fs=FS - 0.3)
    if i < 4:
        arrow(ax, (x0 + lw_ / 2, y - 0.1), (x0 + lw_ / 2, y - gap + 0.1))
        ax.text(x0 + lw_ / 2 + 1.5, y - gap / 2, iface[i], fontsize=FS - 0.8, style="italic", va="center")
yL5 = ytop - 5 * lh - 4 * gap
yL2 = ytop - 2 * lh - gap
poly_arrow(ax, [(x0, yL5 + lh / 2), (1.8, yL5 + lh / 2), (1.8, yL2 + lh / 2), (x0, yL2 + lh / 2)],
           None, ls="--", color=OI["purple"])
ax.text(1.2, (yL5 + yL2 + lh) / 2, "feedback: retrain, update λ", fontsize=FS - 0.8, style="italic",
        color=OI["purple"], rotation=90, va="center", ha="center", bbox=dict(fc="white", ec="none", pad=0.3))
box(ax, 80, yL5, 19, ytop - 0.5 - yL5, fc="white", ec=OI["grey"], ls=(0, (4, 2)))
sx = 89.5
ax.text(sx, ytop - 1.5, "Standards and\nreporting plane", fontsize=FS + 0.2, weight="bold", ha="center", va="top")
for k, (t, yy) in enumerate([("ISO/IEC 21031:2024\nSCI", 48), ("ISO/IEC 30134-2:2026\nPUE", 34), ("GHG Protocol\nScope 2 (location-\nbased)", 18)]):
    box(ax, 81.2, yy, 16.6, 10, t, fc="#f2f2f2", ec=OI["grey"], fs=FS - 0.5)
arrow(ax, (80, yL5 + lh / 2), (x0 + lw_ + 0.2, yL5 + lh / 2), None)
ax.text(78.6, yL5 + lh / 2 + 1, "metrics", fontsize=FS - 1, style="italic", ha="center")
save(fig, OUT, "Fig4_architecture")

# ---------- Fig. 5 Internal working (a, b) ----------
fig, ax = canvas(4.0, 100, 64)
ax.text(0.8, 63, "a", fontsize=FS + 2, weight="bold", va="top")
ax.text(4, 62.6, "Decision engine", fontsize=FS + 0.3, weight="bold", va="top")
ya, ha_ = 40, 15
steps_a = [
 ("Context vector\nx$_r$ (d ≈ 12)", OI["sky"]),
 ("Output-length\nquantiles\n(q$_{50}$, q$_{90}$, q$_{95}$)", OI["green"]),
 ("Per-option estimates\nK × 4 matrix\n[$\\hat{E}$, $\\hat{C}$, $\\hat{L}$, $\\hat{Q}$]", OI["green"]),
 ("Feasibility filter\n$\\hat{L}$ ≤ SLO, $\\hat{Q}$ ≥ Q$_{min}$,\ncapacity", OI["orange"]),
 ("Lagrangian score\nw$_E$$\\hat{E}$ + w$_C$$\\hat{C}$\n+ λ$_L$$\\hat{L}$ − λ$_Q$$\\hat{Q}$", OI["orange"]),
 ("Choose a* = argmin\nor defer by d\n(delay-tolerant)", OI["blue"]),
]
wa = 14.2; ga = (98 - 6 * wa) / 5
for i, (t, c) in enumerate(steps_a):
    x = 1 + i * (wa + ga)
    box(ax, x, ya, wa, ha_, t, fc=tint(c), ec=c, lw=1.1, fs=FS - 0.3)
    if i < 5: arrow(ax, (x + wa + 0.1, ya + ha_ / 2), (x + wa + ga - 0.1, ya + ha_ / 2))
xf = 1 + 3 * (wa + ga) + wa / 2
box(ax, xf - 7, ya - 10, 14, 5, "SLO-safe default", fc=tint(OI["verm"]), ec=OI["verm"], fs=FS - 0.4)
arrow(ax, (xf, ya), (xf, ya - 5), "none feasible", color=OI["verm"], lpos=0.5, loff=(6, -1), fs=FS - 0.9)
ax.text(1, ya - 1.6, "options pruned to K ≈ 20–60 per request", fontsize=FS - 0.8, style="italic", va="top")
ax.text(0.8, 31, "b", fontsize=FS + 2, weight="bold", va="top")
ax.text(4, 30.6, "Energy-accounting engine", fontsize=FS + 0.3, weight="bold", va="top")
yb, hb = 9, 15
steps_b = [
 ("Prefill energy\ne$_p$ · n$_{in}$", OI["purple"]), ("+ Decode energy\ne$_d$ · n$_{out}$", OI["purple"]),
 ("+ Idle share\n+ network energy\ne$_{bit}$ · bits", OI["purple"]), ("× PUE\n(fog, cloud)", OI["grey"]),
 ("× I(t + d)\noperational\ncarbon O", OI["grey"]), ("+ Embodied M\n= TE·(TiR/EL)\n·(RR/ToR)", OI["grey"]),
 ("SCI = (O + M)\nper R\n± Monte Carlo\n95% band", OI["verm"]),
]
wb = 12.4; gb = (98 - 7 * wb) / 6
for i, (t, c) in enumerate(steps_b):
    x = 1 + i * (wb + gb)
    box(ax, x, yb, wb, hb, t, fc=tint(c), ec=c, lw=1.1, fs=FS - 0.4)
    if i < 6: arrow(ax, (x + wb + 0.05, yb + hb / 2), (x + wb + gb - 0.05, yb + hb / 2))
ax.text(1, 6.5, "R = one request or 1,000 tokens. Each term carries a provenance label (reported, modelled or simulated); "
        "equation numbers are added at S3.", fontsize=FS - 0.8, style="italic", va="top")
save(fig, OUT, "Fig5_internal_working")

# ---------- Fig. 6 Process flow ----------
fig, ax = canvas(4.6, 100, 72)
G = OI["grey"]
def pbox(x, y, t, w=15, h=6.5, c=OI["sky"]): box(ax, x - w / 2, y - h / 2, w, h, t, fc=tint(c), ec=c, lw=1.1, fs=FS - 0.3); return (x, y, w, h)
yr = 62
pbox(8.5, yr, "Request\narrives", c=G)
pbox(26, yr, "Sense context\nx$_r$, queue, I(t)")
diamond(ax, 45, yr, 15, 10, "Delay-\ntolerant?", fc=tint(OI["yellow"], .35), ec=OI["orange"], fs=FS - 0.4)
pbox(45, yr - 13, "Defer to low-carbon\nslot (forecast I(t))", w=17, c=OI["green"])
pbox(66, yr, "Generate\ncandidate options", w=16, c=OI["orange"])
diamond(ax, 87, yr, 15, 10, "Any option\nfeasible?", fc=tint(OI["yellow"], .35), ec=OI["orange"], fs=FS - 0.4)
pbox(87, yr - 13, "Fall back to\nSLO-safe default", w=16, c=OI["verm"])
arrow(ax, (16, yr), (18.5, yr)); arrow(ax, (33.5, yr), (37.5, yr)); arrow(ax, (52.5, yr), (58, yr), "no", loff=(0, 0.6))
arrow(ax, (45, yr - 5), (45, yr - 9.75), "yes", lpos=0.4, loff=(2.2, -1)); poly_arrow(ax, [(53.5, yr - 13), (66, yr - 13), (66, yr - 3.25)])
arrow(ax, (74, yr), (79.5, yr)); arrow(ax, (87, yr - 5), (87, yr - 9.75), "no", lpos=0.4, loff=(2.2, -1))
yr2 = 36
pbox(87, yr2, "Choose option a*\n(min Lagrangian score)", w=18, c=OI["orange"])
poly_arrow(ax, [(94.5, yr), (98.5, yr), (98.5, yr2), (96, yr2)], "yes", li=1, loff=(-1.4, 0))
poly_arrow(ax, [(87, yr - 16.25), (87, yr2 + 3.25)])
pbox(65, yr2, "Execute on tier\n(edge / fog / cloud)", w=17, c=OI["blue"])
pbox(44, yr2, "Log energy and\ncarbon (ledger)", w=16, c=OI["purple"])
diamond(ax, 23, yr2, 15, 10, "SLO met?", fc=tint(OI["yellow"], .35), ec=OI["orange"], fs=FS - 0.4)
arrow(ax, (78, yr2), (73.5, yr2)); arrow(ax, (56.5, yr2), (52, yr2)); arrow(ax, (36, yr2), (30.5, yr2))
pbox(8.5, yr2 - 13, "Penalty update\n(raise λ$_L$)", w=14, c=OI["verm"])
poly_arrow(ax, [(15.5, yr2), (8.5, yr2), (8.5, yr2 - 9.75)], "no", li=0, loff=(0, 0.4))
yr3 = 12
diamond(ax, 23, yr3, 15, 10, "Drift\ndetected?", fc=tint(OI["yellow"], .35), ec=OI["orange"], fs=FS - 0.4)
arrow(ax, (23, yr2 - 5), (23, yr3 + 5), "yes", lpos=0.5, loff=(2.4, -1))
poly_arrow(ax, [(8.5, yr2 - 16.25), (8.5, yr3), (15.5, yr3)])
pbox(47, yr3, "Retrain length predictor;\nre-tune multipliers", w=21, c=OI["green"])
arrow(ax, (30.5, yr3), (36.5, yr3), "yes", loff=(0, 0.6))
pbox(76, yr3, "Periodic SCI report\n(per request, per 1,000 tokens)", w=24, c=OI["purple"])
arrow(ax, (57.5, yr3), (64, yr3))
poly_arrow(ax, [(23, yr3 - 5), (23, 2.5), (76, 2.5), (76, yr3 - 3.25)], "no", li=0, loff=(2.2, -0.5))
save(fig, OUT, "Fig6_process_flow")
