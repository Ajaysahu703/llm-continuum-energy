"""S6 analysis: Table 4 and the comparison data for Fig. 7c.  Usage: python -I analyse6.py S5_RUNS S6_RESULTS
Pools the reproduced methods (compare6.py) with the S5 policies on the same evaluation units: Azure 2024 conv and code,
test day 7, seeds 1-5 (10 units).  All values simulated."""
import sys, os, json, glob
import numpy as np, pandas as pd
from scipy import stats
RUNS, OUT = sys.argv[1:3]
Q_MIN = 0.83; rng = np.random.default_rng(6)
rows = []
for f in glob.glob(f'{RUNS}/*.json'):
    d = json.load(open(f)); j = d['job']
    if j['grp'] != 'main' or not j['day'].endswith('day7'): continue
    a = {k: np.asarray(v, float) for k, v in d['acc'].items()}; n = a['n'].sum()
    rows.append(dict(trace=j['day'].replace('_day7', ''), seed=j['seed'], method=j['policy'], Wh_req=(a['Ed'].sum() + a['Ei'].sum()) / 3600 / n,
                     sci=(a['Cd'].sum() + a['Ci'].sum() + a['Ce'].sum()) / n, slo=a['slo'].sum() / n, Q=a['Q'].sum() / n,
                     ttft_p95=float(np.percentile(d['lat']['ttft'], 95)), dec_us=d['decision_us_per_req'], n=n,
                     tiers=(a['tier_n'].sum(0) / n).round(4).tolist()))
S5 = pd.DataFrame(rows)
C = json.load(open(f'{OUT}/compare6_runs.json'))
R6 = pd.DataFrame(C['eval']); R6['n'] = np.nan
D = pd.concat([S5, R6], ignore_index=True)
keep = ['B0_cloud_L', 'B1_energy_greedy_Qfloor', 'B2_LinUCB', 'R_PEARL', 'R_HYBRID', 'R_NSGA', 'R_DRL', 'P', 'P_defer', 'Oracle']
D = D[D.method.isin(keep)]
LBL = {'B0_cloud_L': 'Always cloud-large (B0)', 'B1_energy_greedy_Qfloor': 'Energy-greedy with quality floor (B1)', 'B2_LinUCB': 'Contextual bandit, LinUCB (B2)',
       'R_PEARL': 'Energy-budgeted router (PEARL-style)', 'R_HYBRID': 'Difficulty-threshold router (Hybrid LLM-style)',
       'R_NSGA': 'NSGA-II edge-cloud router (Yu et al.-style)', 'R_DRL': 'Actor-critic DRL offloading (Goudarzi et al.-style)',
       'P': 'Proposed joint policy (P)', 'P_defer': 'Proposed joint policy + deferral (P+defer)', 'Oracle': 'Clairvoyant bound'}
SRC = {'B0_cloud_L': 'this work', 'B1_energy_greedy_Qfloor': 'this work', 'B2_LinUCB': 'Li et al. 2010 (bandit); this work',
       'R_PEARL': 'Chadli et al. 2025, FGCS', 'R_HYBRID': 'Ding et al. 2024, ICLR; Ong et al. 2025, ICLR', 'R_NSGA': 'Yu et al. 2025 (preprint); Mokni & Yassa 2024',
       'R_DRL': 'Goudarzi et al. 2023, IEEE TMC; Zhang et al. 2023, JCC', 'P': 'this work', 'P_defer': 'this work', 'Oracle': 'this work'}
def wil(x, y):
    d = x - y
    if np.allclose(d, 0): return 1.0, 0.0
    p = stats.wilcoxon(x, y, method='exact').pvalue; r = stats.rankdata(np.abs(d[d != 0]))
    return float(p), float((r[d[d != 0] > 0].sum() - r[d[d != 0] < 0].sum()) / r.sum())
piv = {m: D.pivot_table(index=['trace', 'seed'], columns='method', values=m) for m in ('Wh_req', 'sci', 'slo', 'Q', 'ttft_p95')}
units = piv['Wh_req'].dropna().index
out = []
for meth in keep:
    if meth not in piv['Wh_req']: continue
    row = dict(method=meth, label=LBL[meth], source=SRC[meth], units=int(piv['Wh_req'][meth].loc[units].notna().sum()))
    for m in ('Wh_req', 'sci', 'slo', 'Q', 'ttft_p95'): row[m] = float(piv[m][meth].loc[units].mean())
    for m in ('Wh_req', 'sci'):
        for ref, tag in (('B1_energy_greedy_Qfloor', 'best'), ('P_defer', 'Pdefer')):
            x, y = piv[m][meth].loc[units].values, piv[m][ref].loc[units].values
            if tag == 'Pdefer': x, y = y, x          # saving OF P+defer relative to this method: 1 - P_defer / method
            s = 100 * (1 - x / y); row[f'save_{m}_vs_{tag}'] = float(100 * (1 - x.sum() / y.sum()))
            bt = [100 * (1 - x[i].sum() / y[i].sum()) for i in rng.integers(0, len(x), (2000, len(x)))]
            row[f'save_{m}_vs_{tag}_lo'], row[f'save_{m}_vs_{tag}_hi'] = np.percentile(bt, [2.5, 97.5]).tolist()
            if meth != ref: row[f'p_{m}_vs_{tag}'], row[f'rb_{m}_vs_{tag}'] = wil(x, y)
    row['meets_floor'] = bool(row['Q'] >= Q_MIN - 1e-4 and row['slo'] >= 0.99)
    row['tiers'] = np.mean([t for t in D[D.method == meth].tiers], axis=0).round(3).tolist()
    out.append(row)
T4 = pd.DataFrame(out)
# Holm over the comparisons of P_defer against every other method
others = T4[T4.method != 'P_defer']
from itertools import accumulate
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o): run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj
for m in ('Wh_req', 'sci'):
    T4.loc[others.index, f'p_{m}_vs_Pdefer_holm'] = holm(others[f'p_{m}_vs_Pdefer'].values)
T4.to_csv(f'{OUT}/table4_full.csv', index=False)
md = ['| Method | Source | Energy Wh/req | SCI gCO2e/req | SLO % | Quality | P+defer energy saving vs method % [95% CI] | P+defer SCI saving vs method % [95% CI] | Holm P (SCI) | Edge/fog/cloud share |',
      '|---|---|---|---|---|---|---|---|---|---|']
for _, r in T4.iterrows():
    ps = '' if r.method == 'P_defer' else f"{r.p_sci_vs_Pdefer_holm:.3g}"
    se = '' if r.method == 'P_defer' else f"{r.save_Wh_req_vs_Pdefer:.1f} [{r.save_Wh_req_vs_Pdefer_lo:.1f}, {r.save_Wh_req_vs_Pdefer_hi:.1f}]"
    sc = '' if r.method == 'P_defer' else f"{r.save_sci_vs_Pdefer:.1f} [{r.save_sci_vs_Pdefer_lo:.1f}, {r.save_sci_vs_Pdefer_hi:.1f}]"
    md.append(f"| {r.label}{'' if r.meets_floor else ' †'} | {r.source} | {r.Wh_req:.4f} | {r.sci:.4f} | {100 * r.slo:.2f} | {r.Q:.4f} | {se} | {sc} | {ps} | {'/'.join(f'{t:.2f}' for t in r.tiers)} |")
open(f'{OUT}/table4.md', 'w').write('\n'.join(md) + '\n\n† misses the quality floor (0.83) or 99% SLO attainment. Savings are those of P+defer relative to the row (1 - P+defer/row); '
                                    'negative means the row uses less. Units: Azure 2024 conv and code, test day 7, seeds 1-5 (n = 10); exact paired Wilcoxon, Holm over 9 comparisons. All values simulated.\n')
# comparison data for Fig. 7c: saving of each method vs the best baseline on the same units
T4[['method', 'label', 'save_Wh_req_vs_best', 'save_Wh_req_vs_best_lo', 'save_Wh_req_vs_best_hi', 'save_sci_vs_best', 'save_sci_vs_best_lo', 'save_sci_vs_best_hi',
    'meets_floor', 'Q', 'slo']].to_csv(f'{OUT}/fig7c_comparison.csv', index=False)
print(T4[['method', 'Wh_req', 'sci', 'slo', 'Q', 'save_sci_vs_best', 'save_sci_vs_Pdefer', 'meets_floor']].round(4).to_string())
