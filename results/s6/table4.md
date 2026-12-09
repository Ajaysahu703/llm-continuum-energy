| Method | Source | Energy Wh/req | SCI gCO2e/req | SLO % | Quality | P+defer energy saving vs method % [95% CI] | P+defer SCI saving vs method % [95% CI] | Holm P (SCI) | Edge/fog/cloud share |
|---|---|---|---|---|---|---|---|---|---|
| Always cloud-large (B0) † | this work | 0.1445 | 0.0214 | 94.68 | 0.8680 | 77.4 [77.3, 77.5] | 77.8 [76.1, 78.8] | 0.0176 | 0.00/0.00/1.00 |
| Energy-greedy with quality floor (B1) | this work | 0.0382 | 0.0058 | 100.00 | 0.8390 | 14.6 [13.9, 15.4] | 17.8 [15.4, 19.1] | 0.0176 | 0.00/0.00/1.00 |
| Contextual bandit, LinUCB (B2) † | Li et al. 2010 (bandit); this work | 0.0261 | 0.0036 | 99.93 | 0.8184 | -25.1 [-42.3, -8.6] | -30.6 [-42.6, -14.7] | 0.0195 | 0.00/0.00/1.00 |
| Energy-budgeted router (PEARL-style) | Chadli et al. 2025, FGCS | 0.0407 | 0.0060 | 100.00 | 0.8300 | 19.7 [17.1, 21.7] | 21.4 [19.6, 24.2] | 0.0176 | 0.00/0.00/1.00 |
| Difficulty-threshold router (Hybrid LLM-style) | Ding et al. 2024, ICLR; Ong et al. 2025, ICLR | 0.0832 | 0.0076 | 100.00 | 0.8301 | 60.8 [60.0, 61.7] | 37.1 [36.0, 38.8] | 0.0176 | 0.00/0.00/1.00 |
| NSGA-II edge-cloud router (Yu et al.-style) | Yu et al. 2025 (preprint); Mokni & Yassa 2024 | 0.0382 | 0.0058 | 100.00 | 0.8383 | 14.6 [13.9, 15.4] | 18.3 [16.1, 19.7] | 0.0176 | 0.01/0.00/0.99 |
| Actor-critic DRL offloading (Goudarzi et al.-style) | Goudarzi et al. 2023, IEEE TMC; Zhang et al. 2023, JCC | 0.0382 | 0.0058 | 100.00 | 0.8390 | 14.6 [13.9, 15.4] | 17.8 [15.5, 19.1] | 0.0176 | 0.00/0.00/1.00 |
| Proposed joint policy (P) | this work | 0.0328 | 0.0050 | 100.00 | 0.8319 | 0.5 [0.3, 0.6] | 4.6 [4.0, 5.0] | 0.0176 | 0.00/0.00/1.00 |
| Proposed joint policy + deferral (P+defer) | this work | 0.0327 | 0.0047 | 100.00 | 0.8319 |  |  |  | 0.00/0.00/1.00 |
| Clairvoyant bound | this work | 0.0276 | 0.0036 | 100.00 | 0.8300 | -18.2 [-22.5, -13.3] | -33.3 [-40.1, -23.4] | 0.0176 | 0.00/0.00/1.00 |

† misses the quality floor (0.83) or 99% SLO attainment. Savings are those of P+defer relative to the row (1 - P+defer/row); negative means the row uses less. Units: Azure 2024 conv and code, test day 7, seeds 1-5 (n = 10); exact paired Wilcoxon, Holm over 9 comparisons. All values simulated.
