import sys; sys.path.insert(0, sys.argv[1]); from figlib import *
OUT = sys.argv[2]

# ---------- Fig. 1 Conceptual diagram ----------
fig, ax = canvas(3.0, 100, 50)
top, h = 48, 30; y0 = top - h
cols = [
 (1, 18, "Context signals", OI["sky"], "Prompt length\nPredicted output\nlength (quantiles)\nLoad and queue\nDevice / tier state\nNetwork bandwidth\nand latency\nGrid carbon\nintensity I(t)"),
 (22, 18, "Software decisions", OI["orange"], "Model tier (S/M/L)\nPrecision\n(FP16 / INT8 / INT4)\nToken budget τ\nBatch size b\nPlacement tier\nDeferral d\n(delay-tolerant only)"),
 (43, 16, "Execution", OI["blue"], "Edge device\n\nFog node\n\nCloud data\ncentre"),
 (62, 17, "Outcomes", OI["verm"], "Energy E (J)\nCarbon C (gCO₂e)\nLatency L\n(TTFT, TPOT)\nQuality Q\n(benchmark proxy)"),
 (82, 17, "Energy ledger\nand SCI report", OI["purple"], "Prefill + decode\nenergy\n× PUE, × I(t)\n+ embodied share\nSCI per request\nand per 1,000\ntokens ± band"),
]
for x, w, t, c, body in cols:
    box(ax, x, y0, w, h, fc=tint(c), ec=c, lw=1.2)
    ax.text(x + w / 2, top - 1.5, t, ha="center", va="top", fontsize=FS + 0.5, weight="bold")
    ax.text(x + w / 2, y0 + (h - 5) / 2, body, ha="center", va="center", fontsize=FS, linespacing=1.3)
rel = ["inform", "run on", "produce", "recorded in"]
for (x, w, *_), (x2, *_), r in zip(cols[:-1], cols[1:], rel):
    arrow(ax, (x + w + 0.3, y0 + h / 2), (x2 - 0.3, y0 + h / 2), r, loff=(0, 1.2))
poly_arrow(ax, [(90.5, y0), (90.5, y0 - 2.5), (31, y0 - 2.5), (31, y0 - 0.2)],
           "feedback: update multipliers λ, retrain predictor on drift", ls="--", color=OI["purple"], li=1, loff=(0, 0.4))
box(ax, 1, 1.5, 98, 9, fc="white", ec=OI["grey"], ls=(0, (4, 2)))
ax.text(2.5, 6, "Cross-cutting:", fontsize=FS, weight="bold", va="center")
for s_, xs, ww in zip(["Latency SLO", "Quality floor Q$_{min}$", "Uncertainty band\n(Monte Carlo)",
                       "Provenance labels: measured /\nmodelled / simulated / reported"], [15, 29, 45, 63], [12, 14, 16, 34]):
    box(ax, xs, 3, ww, 6, s_, fc="#f2f2f2", ec=OI["grey"], fs=FS - 0.3)
save(fig, OUT, "Fig1_conceptual")

# ---------- Fig. 2 System model ----------
fig, ax = canvas(3.3, 100, 56)
tiers = [
 (1, 15, "Users and IoT\ndevices", OI["grey"], "LLM requests\n(prompt,\ntask type,\ndelay tolerance)"),
 (21, 20, "Edge tier", OI["sky"], "Embedded GPU\n(e.g., Jetson-class,\n15–60 W)\nSmall models,\nINT8/INT4\nP$_e$(u), PUE = 1\nI$_e$(t), capacity"),
 (51, 20, "Fog tier", OI["green"], "Small server with\ninference GPU\n(e.g., L4-class, 72 W)\nSmall/medium models\nP$_f$(u), PUE$_f$\nI$_f$(t), capacity"),
 (80, 19, "Cloud tier", OI["blue"], "Data-centre\naccelerators\n(e.g., H100-class,\n≤ 700 W)\nAll models\nP$_c$(u), PUE$_c$\nI$_c$(t), capacity"),
]
top, h = 50, 28; y0 = top - h
for x, w, t, c, body in tiers:
    box(ax, x, y0, w, h, fc=tint(c), ec=c, lw=1.2)
    ax.text(x + w / 2, top - 1.5, t, ha="center", va="top", fontsize=FS + 0.5, weight="bold")
    ax.text(x + w / 2, y0 + (h - 5) / 2, body, ha="center", va="center", fontsize=FS, linespacing=1.3)
links = [("access network", "B, RTT, e$_{bit}$"), ("metro / access", "B, RTT, e$_{bit}$"), ("wide-area\nnetwork", "B, RTT, e$_{bit}$")]
for (x, w, *_), (x2, *_), (n, p) in zip(tiers[:-1], tiers[1:], links):
    mid = y0 + h / 2 + 3
    arrow(ax, (x + w + 0.3, mid), (x2 - 0.3, mid), style="<|-|>")
    ax.text((x + w + x2) / 2, mid + 1.2, n, ha="center", va="bottom", fontsize=FS - 0.8, style="italic")
    ax.text((x + w + x2) / 2, mid - 1.2, p, ha="center", va="top", fontsize=FS - 0.8)
# decision engine
box(ax, 33, 3, 34, 10, "Context-aware decision engine\n(at the fog tier; per request\nand per interval)",
    fc=tint(OI["orange"], .3), ec=OI["orange"], lw=1.2, fs=FS)
for x, w, *_ in tiers:
    cx = x + w / 2
    ax.plot([cx, cx], [y0, 9.5 if cx < 33 or cx > 67 else 13], color=OI["orange"], ls="--", lw=1)
ax.plot([8.5, 33], [9.5, 9.5], color=OI["orange"], ls="--", lw=1); ax.plot([67, 89.5], [9.5, 9.5], color=OI["orange"], ls="--", lw=1)
ax.text(17, 8.6, "signals up: queue, u, I(t), B", fontsize=FS - 0.8, style="italic", va="top", ha="center")
ax.text(80, 8.6, "decisions down: tier, model, q, b, τ, d", fontsize=FS - 0.8, style="italic", va="top", ha="center")
ax.text(50, 55, "B, bandwidth; RTT, round-trip time; e$_{bit}$, network energy per bit; P(u), power at utilisation u; I(t), carbon intensity",
        ha="center", va="top", fontsize=FS - 0.8, color="#333333")
save(fig, OUT, "Fig2_system_model")
