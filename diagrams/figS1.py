"""Supplementary Fig. S1: evaluation-protocol schematic (matplotlib, shared S2 helpers)."""
import sys; sys.path.insert(0, '/mnt/project-files/s2/code'); from figlib import *
OUT = sys.argv[1]
fig, ax = canvas(2.4, 100, 40)
cols = [
 ("Data (D1–D5)", OI["grey"], "Azure 2024 / 2023,\nBurstGPT traces;\nML.ENERGY,\nEnergy-Languages;\nOWID grid data"),
 ("Time split", OI["sky"], "Days 1–4 train\nDay 5 calibrate\nDays 6–7 test\n(BurstGPT, 2023:\ntest only)"),
 ("Calibration", OI["green"], "Log-linear e$_d$ fit\n(leave-one-family-out)\nTime-to-energy fit\nγ, r$_p$ from data\nand CPU bench"),
 ("Simulation", OI["orange"], "Minute-resolution\nreplay; 11 policies,\n4 reproductions,\nclairvoyant bound;\nscenarios and sweeps"),
 ("Statistics", OI["purple"], "Hourly-block bootstrap\nexact Wilcoxon + Holm\nFriedman–Nemenyi\nMonte Carlo ±20%\n(10,000 draws)"),
]
w, g, y, h = 17.0, 3.0, 9, 29
for i, (t, c, body) in enumerate(cols):
    x = 1 + i * (w + g)
    box(ax, x, y, w, h, body, fc=tint(c), ec=c, lw=1.1, title=t, fs=FS - 0.4)
    if i < 4: arrow(ax, (x + w + 0.2, y + h / 2), (x + w + g - 0.2, y + h / 2))
ax.text(50, 5.5, "No test-day data reached the predictor, the calibration or the tuning of any policy.\nTraces and ML.ENERGY data were measured by their sources; all energy values here are modelled or simulated.", ha="center", va="center", fontsize=FS - 1.0, style="italic")
save(fig, OUT, "FigS1_protocol")
