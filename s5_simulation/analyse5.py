"""S5 analysis: aggregate simulation runs into Table 3, statistics, Monte Carlo uncertainty, prediction tests P1-P6
and Figs. 7-10.  Usage: python -I analyse5.py RUNS_DIR S4_RESULTS OUT_RESULTS OUT_FIGS
Provenance: every energy/carbon number produced here is 'simulated' (trace-driven model); D3/D4 values are 'reported'
and their fitted counterparts 'modelled'; CPU micro-benchmark values are 'measured' (CPU time only)."""
import sys, os, json, glob, itertools
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 's2', 'code'))
from figlib import OI, plt, save, W_IN
import matplotlib   # Okabe-Ito palette, Liberation Sans, >=7 pt
sys.path.insert(0, os.path.dirname(__file__))
from config import GRID, SCENARIOS, SLO, Q_MIN
RUNS, RES4, OUT, FIG = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
J_WH = 3600.0; rng = np.random.default_rng(20261208); NBOOT = 2000; NMC = 10000
TIERS = ['edge', 'fog', 'cloud']
BASE = ['B0_cloud_L', 'B0_edge_S', 'B0_latency_greedy', 'B1_len_threshold', 'B1_energy_greedy', 'B1_energy_greedy_Qfloor',
        'B1_carbon_greedy', 'B1_fixed_deferral', 'B2_LinUCB']
MAIN = BASE + ['P', 'P_defer']
LBL = {'B0_cloud_L': 'B0 cloud-large', 'B0_edge_S': 'B0 edge-small', 'B0_latency_greedy': 'B0 latency-greedy',
       'B1_len_threshold': 'B1 length-threshold', 'B1_energy_greedy': 'B1 energy-greedy', 'B1_energy_greedy_Qfloor': 'B1 energy-greedy+Q',
       'B1_carbon_greedy': 'B1 carbon-greedy', 'B1_fixed_deferral': 'B1 fixed deferral', 'B2_LinUCB': 'B2 LinUCB',
       'P': 'P (joint)', 'P_defer': 'P+defer (joint)', 'Oracle': 'Clairvoyant bound'}

# ------------------------------------------------------------------ load
R = []
for f in sorted(glob.glob(f'{RUNS}/*.json')):
    d = json.load(open(f)); a = {k: np.asarray(v, float) for k, v in d['acc'].items()}; j = d['job']
    R.append(dict(grp=j['grp'], day=j['day'], seed=j['seed'], policy=j['policy'], kw=j['kw'], a=a, d=d))
print('runs', len(R))
def sel(grp, policy=None, **kw):
    out = [r for r in R if r['grp'] == grp and (policy is None or r['policy'] == policy)]
    for k, v in kw.items(): out = [r for r in out if r['kw'].get(k) == v]
    return out
def tot(a):
    """Per-run totals. E in J, C in g."""
    n = a['n'].sum(); Ed, Ei = a['Ed'].sum(), a['Ei'].sum(); Cop = a['Cd'].sum() + a['Ci'].sum(); Ce = a['Ce'].sum()
    return dict(n=n, E=Ed + Ei, Ed=Ed, Ei=Ei, Cop=Cop, Ce=Ce, C=Cop + Ce, slo=a['slo'].sum(), Q=a['Q'].sum(), tok=a['tok'].sum())
def metrics(a):
    t = tot(a)
    return dict(Wh_req=t['E'] / J_WH / t['n'], Wh_ktok=t['E'] / J_WH / t['tok'] * 1e3, gop_req=t['Cop'] / t['n'], sci=t['C'] / t['n'],
                slo=t['slo'] / t['n'], Q=t['Q'] / t['n'])
def hourly(runs):
    """Stack hourly arrays across runs: dict of (runs, 24) arrays for the ratio statistics."""
    H = {k: np.stack([r['a'][k] if r['a'][k].ndim == 1 else r['a'][k].sum(1) for r in runs]) for k in ('n', 'Ed', 'Ei', 'Cd', 'Ci', 'Ce', 'slo', 'Q', 'tok')}
    H['E'] = H['Ed'] + H['Ei']; H['C'] = H['Cd'] + H['Ci'] + H['Ce']; H['Cop'] = H['Cd'] + H['Ci']
    return H
RAT = dict(Wh_req=('E', 'n', 1 / J_WH), Wh_ktok=('E', 'tok', 1e3 / J_WH), gop_req=('Cop', 'n', 1), sci=('C', 'n', 1), slo=('slo', 'n', 1), Q=('Q', 'n', 1))
def ratio(H, m, idx=None):
    num, den, s = RAT[m]; x, y = H[num], H[den]
    if idx is not None: x, y = x[:, idx], y[:, idx]
    return s * x.sum() / max(y.sum(), 1e-12)
BIDX = rng.integers(0, 24, size=(NBOOT, 24))     # hourly-block bootstrap indices shared by all policies (paired)
def boot_ci(H, m):
    hv = H['n'].sum(0) > 0; v = np.array([ratio(H, m, i) for i in BIDX if hv[i].any()])
    return np.percentile(v, [2.5, 97.5])
def boot_saving(Hp, Hb, m):
    v = np.array([1 - ratio(Hp, m, i) / ratio(Hb, m, i) for i in BIDX])
    return 100 * (1 - ratio(Hp, m) / ratio(Hb, m)), np.percentile(100 * v, [2.5, 97.5])
def per_unit(runs, m):
    """Per (day, seed) metric for paired tests."""
    return {(r['day'], r['seed'], json.dumps(r['kw'], sort_keys=True)): metrics(r['a'])[m] for r in runs}
def paired(runs_p, runs_b, m):
    up, ub = per_unit(runs_p, m), per_unit(runs_b, m)
    ks = sorted(set(k[:2] for k in up) & set(k[:2] for k in ub))
    gp = {k[:2]: v for k, v in up.items()}; gb = {k[:2]: v for k, v in ub.items()}
    x = np.array([gp[k] for k in ks]); y = np.array([gb[k] for k in ks]); return x, y
def wilcoxon_exact(x, y):
    d = x - y
    if np.allclose(d, 0): return 1.0, 0.0
    res = stats.wilcoxon(x, y, method='exact' if len(d) <= 50 else 'auto', zero_method='wilcox')
    r_ = stats.rankdata(np.abs(d[d != 0])); wp, wm = r_[d[d != 0] > 0].sum(), r_[d[d != 0] < 0].sum()
    return float(res.pvalue), float((wp - wm) / (wp + wm))       # matched-pairs rank-biserial correlation
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o): run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj

# ------------------------------------------------------------------ main results (S-MIX, autoscaled, 4 test trace-days x 5 seeds)
main = {p: sel('main', p) for p in MAIN + ['Oracle']}
Hm = {p: hourly(v) for p, v in main.items()}
rows = []
for p in MAIN + ['Oracle']:
    row = dict(policy=p, label=LBL[p], runs=len(main[p]))
    for m in RAT:
        row[m] = ratio(Hm[p], m); row[m + '_lo'], row[m + '_hi'] = boot_ci(Hm[p], m)
    rows.append(row)
T3 = pd.DataFrame(rows).set_index('policy')
# best baseline: lowest SCI per request among baselines that meet the quality floor and >= 99% SLO attainment
elig = [p for p in BASE if T3.loc[p, 'Q'] >= Q_MIN - 1e-4 and T3.loc[p, 'slo'] >= 0.99]
BEST = min(elig, key=lambda p: T3.loc[p, 'sci']) if elig else 'B1_energy_greedy_Qfloor'
print('eligible baselines', elig, 'best', BEST)
for p in MAIN + ['Oracle']:
    for m in ('Wh_req', 'sci'):
        s, ci = boot_saving(Hm[p], Hm[BEST], m); T3.loc[p, f'save_{m}'] = s; T3.loc[p, f'save_{m}_lo'], T3.loc[p, f'save_{m}_hi'] = ci
        x, y = paired(main[p], main[BEST], m); pv, rb = wilcoxon_exact(x, y) if p != BEST else (np.nan, np.nan)
        T3.loc[p, f'p_{m}'] = pv; T3.loc[p, f'rb_{m}'] = rb
    T3.loc[p, 'dec_us'] = np.mean([r['d']['decision_us_per_req'] for r in main[p]])
    T3.loc[p, 'defer_share'] = sum(r['a']['defer_n'].sum() for r in main[p]) / sum(r['a']['n'].sum() for r in main[p])
# Holm across the 10 comparisons of P_defer against every other policy (energy and SCI)
hol = {}
for m in ('Wh_req', 'sci'):
    others = [p for p in MAIN if p != 'P_defer']
    ps = [wilcoxon_exact(*paired(main['P_defer'], main[p], m))[0] for p in others]
    hol[m] = dict(zip(others, zip(ps, holm(ps))))
# Friedman + Nemenyi over the 11 policies (20 blocks)
fried = {}
for m in ('Wh_req', 'sci'):
    U = {p: per_unit(main[p], m) for p in MAIN}; ks = sorted(set.intersection(*[set(k[:2] for k in U[p]) for p in MAIN]))
    M = np.array([[{k[:2]: v for k, v in U[p].items()}[k] for p in MAIN] for k in ks])
    st, pv = stats.friedmanchisquare(*M.T); ranks = np.apply_along_axis(stats.rankdata, 1, M).mean(0)
    q05 = 3.219  # studentised range / sqrt(2) for k = 11, alpha = 0.05 (Demsar 2006, Table 5)
    CD = q05 * np.sqrt(len(MAIN) * (len(MAIN) + 1) / (6 * len(ks)))
    fried[m] = dict(chi2=float(st), p=float(pv), N=len(ks), k=len(MAIN), mean_rank=dict(zip(MAIN, ranks.round(2).tolist())), nemenyi_CD=float(CD),
                    P_defer_vs_best_rank_gap=float(ranks[MAIN.index(BEST)] - ranks[MAIN.index('P_defer')]))

# ------------------------------------------------------------------ ablations (4 trace-days x 3 seeds, paired with P_defer main seeds 1-3)
ABL = sorted({r['grp'].split(':')[1] for r in R if r['grp'].startswith('ablation:')})
ref = [r for r in main['P_defer'] if r['seed'] <= 3]; Href = hourly(ref)
abl_rows, abl_p = [], {}
for a_ in ABL:
    ru = sel('ablation:' + a_); H = hourly(ru); row = dict(policy='abl:' + a_, label='P+defer, ' + a_.replace('_', ' '), runs=len(ru))
    for m in RAT: row[m] = ratio(H, m); row[m + '_lo'], row[m + '_hi'] = boot_ci(H, m)
    for m in ('Wh_req', 'sci'):
        s, ci = boot_saving(H, Hm[BEST], m); row[f'save_{m}'] = s; row[f'save_{m}_lo'], row[f'save_{m}_hi'] = ci
        x, y = paired(ru, main[BEST], m); row[f'p_{m}'], row[f'rb_{m}'] = wilcoxon_exact(x, y)
        d, dci = boot_saving(H, Href, m); row[f'delta_vs_full_{m}'] = -d; row[f'delta_vs_full_{m}_lo'], row[f'delta_vs_full_{m}_hi'] = -dci[1], -dci[0]
        xf, yf = paired(ru, ref, m); abl_p.setdefault(m, {})[a_] = wilcoxon_exact(xf, yf)[0]
    row['dec_us'] = np.mean([r['d']['decision_us_per_req'] for r in ru]); abl_rows.append(row)
for m in abl_p:
    adj = holm(list(abl_p[m].values()))
    for (a_, pv), pa in zip(abl_p[m].items(), adj):
        for row in abl_rows:
            if row['policy'] == 'abl:' + a_: row[f'p_vs_full_{m}'] = pv; row[f'p_vs_full_{m}_holm'] = pa
T3full = pd.concat([T3.reset_index(), pd.DataFrame(abl_rows)], ignore_index=True)
T3full.to_csv(f'{OUT}/table3_full.csv', index=False)

def fmt(v, lo, hi, d=4): return f'{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'
def fp(p):
    if not np.isfinite(p): return 'ref.'
    return f'{p:.2g}' if p >= 1e-3 else f'{p:.1e}'
md = ['| Policy | Energy, Wh/req [95% CI] | Wh/1,000 tok | Operational gCO2e/req | SCI gCO2e/req [95% CI] | SLO % | Quality | Energy saving vs best % [CI] | SCI saving vs best % [CI] | P (energy) | P (SCI) | r_rb |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|']
for _, r in T3full.iterrows():
    md.append(f"| {r['label']} | {fmt(r.Wh_req, r.Wh_req_lo, r.Wh_req_hi)} | {r.Wh_ktok:.3f} | {r.gop_req:.4f} | {fmt(r.sci, r.sci_lo, r.sci_hi)} | "
              f"{100 * r.slo:.2f} | {r.Q:.4f} | {r.save_Wh_req:.1f} [{r.save_Wh_req_lo:.1f}, {r.save_Wh_req_hi:.1f}] | {r.save_sci:.1f} [{r.save_sci_lo:.1f}, {r.save_sci_hi:.1f}] | "
              f"{fp(r.p_Wh_req)} | {fp(r.p_sci)} | {'' if not np.isfinite(r.rb_sci) else f'{r.rb_sci:+.2f}'} |")
open(f'{OUT}/table3.md', 'w').write('\n'.join(md) + '\n')

# ------------------------------------------------------------------ Monte Carlo: correlated +-20% parameter uncertainty (post hoc, decisions fixed)
def comp(runs):
    """Per-tier component totals summed over runs: Ed, Ei (J), Cd, Ci (g) and Ce (g)."""
    return {k: sum(r['a'][k].sum(0) for r in runs) for k in ('Ed', 'Ei', 'Cd', 'Ci', 'Ce')} | dict(n=sum(r['a']['n'].sum() for r in runs))
GROUPS = ['e_d edge', 'e_d fog', 'e_d cloud', 'P_idle edge', 'P_idle fog', 'P_idle cloud', 'I edge', 'I fog', 'I cloud', 'embodied', 'PUE']
def apply(c, m):
    md_, mi_, mI = m[0:3], m[3:6], m[6:9]; me, mp = m[9], m[10]
    E = mp * ((c['Ed'] * md_).sum() + (c['Ei'] * mi_).sum())
    C = mp * ((c['Cd'] * md_ * mI).sum() + (c['Ci'] * mi_ * mI).sum()) + me * c['Ce'].sum()
    return E / J_WH / c['n'], C / c['n']
def mc_draws(n, rho=0.5, half=0.2):
    k = len(GROUPS); S = np.full((k, k), rho); np.fill_diagonal(S, 1.0)
    z = rng.multivariate_normal(np.zeros(k), S, size=n); u = stats.norm.cdf(z)        # Gaussian copula, uniform margins
    return 1 - half + 2 * half * u
cP, cB = comp(main['P_defer']), comp(main[BEST]); Mmc = mc_draws(NMC)
mcE = np.array([1 - apply(cP, m)[0] / apply(cB, m)[0] for m in Mmc]) * 100
mcC = np.array([1 - apply(cP, m)[1] / apply(cB, m)[1] for m in Mmc]) * 100
cL = comp(main['B0_cloud_L'])
mcE_L = np.array([1 - apply(cP, m)[0] / apply(cL, m)[0] for m in Mmc]) * 100
mcC_L = np.array([1 - apply(cP, m)[1] / apply(cL, m)[1] for m in Mmc]) * 100
MC = dict(draws=NMC, correlation=0.5, half_width=0.2, reference=BEST,
          energy_saving_vs_best=dict(median=float(np.median(mcE)), ci95=np.percentile(mcE, [2.5, 97.5]).tolist(), P_le_0=float((mcE <= 0).mean())),
          sci_saving_vs_best=dict(median=float(np.median(mcC)), ci95=np.percentile(mcC, [2.5, 97.5]).tolist(), P_le_0=float((mcC <= 0).mean())),
          energy_saving_vs_cloudL=dict(median=float(np.median(mcE_L)), ci95=np.percentile(mcE_L, [2.5, 97.5]).tolist()),
          sci_saving_vs_cloudL=dict(median=float(np.median(mcC_L)), ci95=np.percentile(mcC_L, [2.5, 97.5]).tolist()))
# MC with independent draws (rho = 0) as a robustness check on the copula choice
M0 = mc_draws(NMC, rho=0.0); mc0 = np.array([1 - apply(cP, m)[1] / apply(cB, m)[1] for m in M0]) * 100
MC['sci_saving_vs_best_independent'] = dict(median=float(np.median(mc0)), ci95=np.percentile(mc0, [2.5, 97.5]).tolist())
# hourly MC bands for Fig 10b (energy per request per hour, P_defer vs best)
def comp_h(runs):
    return {k: sum(r['a'][k] for r in runs) for k in ('Ed', 'Ei', 'Cd', 'Ci', 'Ce')} | dict(n=sum(r['a']['n'] for r in runs))
chP, chB = comp_h(main['P_defer']), comp_h(main[BEST]); sub = Mmc[:2000]
def apply_h(c, m):
    E = m[10] * ((c['Ed'] * m[0:3]).sum(1) + (c['Ei'] * m[3:6]).sum(1))
    C = m[10] * ((c['Cd'] * m[0:3] * m[6:9]).sum(1) + (c['Ci'] * m[3:6] * m[6:9]).sum(1)) + m[9] * c['Ce'].sum(1)
    return E / J_WH / np.maximum(c['n'], 1), C / np.maximum(c['n'], 1)
bandP = np.array([apply_h(chP, m)[1] for m in sub]); bandB = np.array([apply_h(chB, m)[1] for m in sub])
bandS = 100 * (1 - bandP / bandB)

# ------------------------------------------------------------------ tornado: +-20% one at a time (post hoc) + re-simulated sweeps
base_s = 100 * (1 - apply(cP, np.ones(11))[1] / apply(cB, np.ones(11))[1])
torn = []
for i, g in enumerate(GROUPS):
    lo_m, hi_m = np.ones(11), np.ones(11); lo_m[i], hi_m[i] = 0.8, 1.2
    s_lo = 100 * (1 - apply(cP, lo_m)[1] / apply(cB, lo_m)[1]); s_hi = 100 * (1 - apply(cP, hi_m)[1] / apply(cB, hi_m)[1])
    torn.append(dict(param=g + ' ±20%', lo=s_lo, hi=s_hi, kind='post hoc'))
def sweep_saving(grp, key, vals, pol_b=None):
    out = {}
    for v in vals:
        rp, rb = sel(grp, 'P_defer', **{key: v}), sel(grp, pol_b or 'B1_energy_greedy_Qfloor', **{key: v})
        if rp and rb: out[v] = 100 * (1 - metrics(rp[0]['a'])['sci'] / metrics(rb[0]['a'])['sci'])
    return out
sw = {'r_p 0.01–0.20': sweep_saving('rprefill', 'r_prefill', (0.01, 0.2)), 'Q_min 0.80–0.86': sweep_saving('qmin', 'Q_min', (0.80, 0.86)),
      'load ×0.5–×4': sweep_saving('load', 'load_factor', (0.5, 4.0))}
for k, v in sw.items():
    if len(v) == 2: a, b = list(v.values()); torn.append(dict(param=k, lo=a, hi=b, kind='re-simulated'))
TORN = pd.DataFrame(torn); TORN['span'] = (TORN.hi - TORN.lo).abs(); TORN = TORN.sort_values('span')
TORN.to_csv(f'{OUT}/tornado.csv', index=False)

# ------------------------------------------------------------------ scenarios, load, cross-trace, cross-year, grid, r_p, Q_min
scen_rows = []
for r in sel('scenario'):
    m = metrics(r['a']); scen_rows.append(dict(scenario=r['kw'].get('scenario'), pool=r['kw'].get('pool', 'autoscaled'), policy=r['policy'], day=r['day'], seed=r['seed'], **m))
for r in main['B0_cloud_L'] + main['B1_energy_greedy_Qfloor'] + main['P_defer']:
    if r['seed'] <= 2: scen_rows.append(dict(scenario='S-MIX', pool='autoscaled', policy=r['policy'], day=r['day'], seed=r['seed'], **metrics(r['a'])))
SC = pd.DataFrame(scen_rows); SC.to_csv(f'{OUT}/scenario_runs.csv', index=False)
SCg = SC.groupby(['scenario', 'pool', 'policy'])[['Wh_req', 'sci', 'gop_req', 'slo', 'Q']].agg(['mean', 'std', 'count'])
SCg.to_csv(f'{OUT}/scenario_summary.csv')
scen_sav = {}
for (s_, pl), g in SC.groupby(['scenario', 'pool']):
    pv = g[g.policy == 'P_defer'].set_index(['day', 'seed']); bv = g[g.policy == 'B1_energy_greedy_Qfloor'].set_index(['day', 'seed']); lv = g[g.policy == 'B0_cloud_L'].set_index(['day', 'seed'])
    k = pv.index.intersection(bv.index)
    scen_sav[f'{s_}|{pl}'] = dict(sci_saving_vs_Qfloor=float(100 * (1 - pv.loc[k, 'sci'].sum() / bv.loc[k, 'sci'].sum())),
                                  sci_saving_vs_cloudL=float(100 * (1 - pv.loc[k, 'sci'].sum() / lv.loc[k, 'sci'].sum())),
                                  energy_saving_vs_Qfloor=float(100 * (1 - pv.loc[k, 'Wh_req'].sum() / bv.loc[k, 'Wh_req'].sum())),
                                  wilcoxon_p_sci=wilcoxon_exact(pv.loc[k, 'sci'].values, bv.loc[k, 'sci'].values)[0], n=len(k))
LD = pd.DataFrame([dict(load=r['kw']['load_factor'], policy=r['policy'], **metrics(r['a']),
                        tier_share=(r['a']['tier_n'].sum(0) / r['a']['tier_n'].sum()).round(4).tolist()) for r in sel('load')]).sort_values(['policy', 'load'])
LD.to_csv(f'{OUT}/load_sweep.csv', index=False)
def xgroup(grp, pols):
    rows = []
    for r in sel(grp):
        if r['policy'] in pols: rows.append(dict(day=r['day'], seed=r['seed'], policy=r['policy'], **metrics(r['a'])))
    return pd.DataFrame(rows)
XT = xgroup('crosstrace', ['B0_cloud_L', 'B1_len_threshold', 'B1_energy_greedy_Qfloor', 'P_defer']); XT.to_csv(f'{OUT}/crosstrace_runs.csv', index=False)
XY = xgroup('crossyear', ['B0_cloud_L', 'B1_len_threshold', 'B1_energy_greedy_Qfloor', 'P_defer']); XY.to_csv(f'{OUT}/crossyear_runs.csv', index=False)
def sav_tab(df, ref_pol, m='sci'):
    out = {}
    for pol in df.policy.unique():
        if pol == 'P_defer': continue
        p_ = df[df.policy == 'P_defer'].set_index(['day', 'seed'])[m]; b_ = df[df.policy == pol].set_index(['day', 'seed'])[m]; k = p_.index.intersection(b_.index)
        s = 100 * (1 - p_[k].values / b_[k].values)
        out[pol] = dict(mean=float(s.mean()), ci95=np.percentile([rng.choice(s, len(s)).mean() for _ in range(NBOOT)], [2.5, 97.5]).tolist(),
                        wilcoxon_p=wilcoxon_exact(p_[k].values, b_[k].values)[0], n=len(k))
    return out
cross = dict(burstgpt=dict(sci=sav_tab(XT, None), energy=sav_tab(XT, None, 'Wh_req'),
                           P_defer_slo=float(XT[XT.policy == 'P_defer'].slo.mean()), P_defer_Q=float(XT[XT.policy == 'P_defer'].Q.mean())),
             azure2023=dict(sci=sav_tab(XY, None), energy=sav_tab(XY, None, 'Wh_req'),
                            P_defer_slo=float(XY[XY.policy == 'P_defer'].slo.mean()), P_defer_Q=float(XY[XY.policy == 'P_defer'].Q.mean())))
GR = pd.DataFrame([dict(A=r['kw']['A_diurnal'], dmax=r['kw']['dmax'], policy=r['policy'], **metrics(r['a']),
                        defer_n=r['a']['defer_n'].sum(), defer_saved_g=r['a']['defer_saved_g'].sum(), Cd=r['a']['Cd'].sum()) for r in sel('grid')])
GR.to_csv(f'{OUT}/grid_sweep.csv', index=False)
RP = pd.DataFrame([dict(r_prefill=r['kw']['r_prefill'], policy=r['policy'], **metrics(r['a'])) for r in sel('rprefill')]); RP.to_csv(f'{OUT}/rprefill_sweep.csv', index=False)
QM = pd.DataFrame([dict(Q_min=r['kw']['Q_min'], policy=r['policy'], **metrics(r['a']), ttft_p95=float(np.percentile(r['d']['lat']['ttft'], 95))) for r in sel('qmin')])
QM.to_csv(f'{OUT}/qmin_sweep.csv', index=False)

# continuum scenarios (tier knob): carbon-inverted grid, capacity-constrained cloud, carbon-priority weights
CT = pd.DataFrame([dict(grp=r['grp'].split(':')[1], policy=r['policy'] + ('|' + r['kw']['tag'] if r['kw'].get('tag') else '') + (f"|wC={r['kw']['w_carbon']:g}" if 'w_carbon' in r['kw'] else ''),
                        day=r['day'], seed=r['seed'], **metrics(r['a']), edge=r['a']['tier_n'][:, 0].sum() / r['a']['n'].sum(), fog=r['a']['tier_n'][:, 1].sum() / r['a']['n'].sum(),
                        cloud=r['a']['tier_n'][:, 2].sum() / r['a']['n'].sum()) for r in R if r['grp'].startswith('cont:')])
CT.to_csv(f'{OUT}/continuum_runs.csv', index=False)
CTs = CT.groupby(['grp', 'policy'])[['Wh_req', 'sci', 'slo', 'Q', 'edge', 'fog', 'cloud']].mean().round(5); CTs.to_csv(f'{OUT}/continuum_summary.csv')
tier_main = {p: (sum(r['a']['tier_n'].sum(0) for r in main[p]) / sum(r['a']['n'].sum() for r in main[p])).round(4).tolist() for p in MAIN + ['Oracle']}

# ------------------------------------------------------------------ prediction tests P1-P6
PT = {}
# P1: saving over always-large by prompt-length bin
p1 = []
for day, seed in itertools.product(('azure2024_conv_day6', 'azure2024_code_day6'), (1, 2, 3)):
    rp = [r for r in sel('p1bins', 'P_defer') if r['day'] == day and r['seed'] == seed]; rl = [r for r in sel('p1bins', 'B0_cloud_L') if r['day'] == day and r['seed'] == seed]
    if not rp or not rl: continue
    eP = np.array(rp[0]['d']['Ebin']) / np.maximum(rp[0]['d']['nbin'], 1); eL = np.array(rl[0]['d']['Ebin']) / np.maximum(rl[0]['d']['nbin'], 1)
    for b in range(5):
        if rp[0]['d']['nbin'][b] > 50: p1.append(dict(day=day, seed=seed, bin=b, saving=100 * (1 - eP[b] / eL[b]), n=rp[0]['d']['nbin'][b]))
P1 = pd.DataFrame(p1); P1.to_csv(f'{OUT}/p1_saving_by_prompt_bin.csv', index=False)
rho1, pv1 = stats.spearmanr(P1['bin'], P1['saving'])
# share-of-short-prompts version: across all main trace-days, saving vs share of prompts < 512 tokens
PT['P1'] = dict(test='dynamic-energy saving of P+defer over B0 cloud-large by prompt-length bin (<256, 256-511, 512-1023, 1024-2047, >=2048 tokens)',
                spearman_rho=float(rho1), p=float(pv1), mean_by_bin=P1.groupby('bin').saving.mean().round(2).to_dict(),
                verdict='supported' if (rho1 < 0 and pv1 < 0.05) else 'refuted' if pv1 >= 0.05 or rho1 > 0 else 'n/a',
                note='P1 predicts a larger saving for SHORT prompts, i.e. saving should fall as the bin index rises (rho < 0).')
# P2: deferral carbon saving vs amplitude A and window
g2 = GR[GR.policy == 'P_defer'].copy(); gP = GR[GR.policy == 'P'].set_index(['A', 'dmax'])
g2['defer_saving_pct'] = [100 * (1 - r.gop_req / gP.loc[(r.A, r.dmax), 'gop_req']) for r in g2.itertuples()]
rA, pA = stats.spearmanr(g2.A, g2.defer_saved_g); rD, pD = stats.spearmanr(g2.dmax, g2.defer_saved_g)
PT['P2'] = dict(test='carbon saved by deferral (P+defer vs P) across A in {0, 0.15, 0.3, 0.5} and window in {2, 6, 12} h',
                spearman_A=float(rA), p_A=float(pA), spearman_window=float(rD), p_window=float(pD),
                saved_g_at_A0=float(g2[g2.A == 0].defer_saved_g.max()),
                table=g2[['A', 'dmax', 'defer_n', 'defer_saved_g', 'defer_saving_pct']].round(4).to_dict('records'),
                bound_check='saving per deferred kWh <= 2*A*Ibar by construction of the sinusoid (peak-to-trough); checked in grid_sweep.csv')
# bound check: saved g <= 2*A*Ibar(tier) * deferred kWh; deferred kWh not stored separately, use Cd/I as an upper bound on deferred energy
PT['P2']['verdict'] = 'supported' if (rA > 0 and pA < 0.05) else 'partly supported' if rA > 0 else 'refuted'
# P3: load sweep, SLO and tier shift
ldp = LD[LD.policy == 'P_defer']; ldb = LD[LD.policy == 'B1_energy_greedy_Qfloor']
PT['P3'] = dict(test='load x0.5-x4 on Azure conv day 6: SLO attainment and tier share',
                P_defer=ldp[['load', 'slo', 'Wh_req', 'tier_share']].to_dict('records'), Qfloor=ldb[['load', 'slo', 'Wh_req', 'tier_share']].to_dict('records'),
                cloudL=LD[LD.policy == 'B0_cloud_L'][['load', 'slo', 'Wh_req']].to_dict('records'))
# P4: phase-split vs single-rate energy on the measured CPU micro-benchmark (CPU seconds as the energy proxy)
mb = json.load(open(f'{RES4}/cpu_microbench.json'))['runs']; mb = pd.DataFrame([r for r in mb if r['B'] == 1])
tp = mb.prefill_cpu_s_per_token.mean(); td = mb.decode_cpu_s_per_token.mean()
true_t = mb.prefill_cpu_s + mb.decode_cpu_s
single = (true_t.sum() / (mb.n_in + mb.n_out).sum()) * (mb.n_in + mb.n_out)
split = tp * mb.n_in + td * mb.n_out
PT['P4'] = dict(test='measured CPU micro-benchmark (B = 1, FP32 and INT8): single-rate vs phase-split time model',
                MAPE_single=float(np.mean(np.abs(single - true_t) / true_t) * 100), MAPE_split=float(np.mean(np.abs(split - true_t) / true_t) * 100),
                bias_single_by_ratio=[dict(ratio_in_out=float(a / b), bias_pct=float(100 * (s - t) / t)) for a, b, s, t in zip(mb.n_in, mb.n_out, single, true_t)],
                note='D3 reports no prefill/decode split, so the D3 arm of P4 cannot be run; the CPU arm uses CPU time, not energy.')
bs = np.array([x['bias_pct'] for x in PT['P4']['bias_single_by_ratio']]); PT['P4']['sign_change'] = bool((bs > 0).any() and (bs < 0).any())
PT['P4']['verdict'] = 'supported' if PT['P4']['sign_change'] and PT['P4']['MAPE_split'] < PT['P4']['MAPE_single'] else 'partly supported' if PT['P4']['MAPE_split'] < PT['P4']['MAPE_single'] else 'refuted'
# P5: MC band excludes zero
PT['P5'] = dict(test='MC (10,000 draws, correlated +-20%) on the SCI saving of P+defer vs best baseline and vs cloud-large',
                vs_best=MC['sci_saving_vs_best'], vs_cloudL=MC['sci_saving_vs_cloudL'],
                verdict='supported' if MC['sci_saving_vs_cloudL']['ci95'][0] > 0 else 'refuted')
# P6: joint vs best single knob
single_k = [a_ for a_ in ABL if a_.startswith('only_')]
best_single = min(single_k, key=lambda a_: [r for r in abl_rows if r['policy'] == 'abl:' + a_][0]['Wh_req'])
rs = sel('ablation:' + best_single); x, y = paired(ref, rs, 'Wh_req'); p6, rb6 = wilcoxon_exact(x, y)
p6s = [wilcoxon_exact(*paired(ref, sel('ablation:' + a_), 'Wh_req'))[0] for a_ in single_k]
slo_ref = metrics_ref = ratio(Href, 'slo'); slo_bs = ratio(hourly(rs), 'slo')
PT['P6'] = dict(test='full joint policy vs each single-knob ablation (energy, paired over 12 units, Holm over 4)', best_single=best_single,
                energy_full=ratio(Href, 'Wh_req'), energy_best_single=ratio(hourly(rs), 'Wh_req'), slo_full=slo_ref, slo_best_single=slo_bs,
                p_exact=p6, rank_biserial=rb6, holm=dict(zip(single_k, holm(p6s).tolist())),
                verdict='supported' if holm(p6s)[single_k.index(best_single)] < 0.05 and x.mean() < y.mean() else 'refuted')

# ------------------------------------------------------------------ predictor + decision overhead
calib = json.load(open(os.path.join(OUT, 'predictor_calibration.json')))
cov = pd.DataFrame([dict(key=k, **v['test_coverage']) for k, v in calib.items()])
overhead = dict(P_defer_us_per_req=float(T3.loc['P_defer', 'dec_us']), P_us_per_req=float(T3.loc['P', 'dec_us']), LinUCB_us_per_req=float(T3.loc['B2_LinUCB', 'dec_us']),
                note='wall-clock of the vectorised decision step per request on the 4-vCPU cloud host (measured), excluding the length predictor')

summary = dict(continuum=CTs.reset_index().to_dict('records'), tier_share_main=tier_main, best_baseline=BEST, eligible_baselines=elig, holm_P_defer_vs_others=hol, friedman=fried, monte_carlo=MC, scenarios=scen_sav, cross=cross,
               predictions=PT, overhead=overhead, predictor_coverage=dict(azure_q90_mean=float(cov[cov.key.str.startswith('azure2024')].q90.mean()),
                                                                         burstgpt_q90_mean=float(cov[cov.key.str.startswith('burstgpt')].q90.mean()),
                                                                         azure2023_q90_mean=float(cov[cov.key.str.startswith('azure2023')].q90.mean())),
               provenance='all energy/carbon values simulated; D3/D4 reported vs modelled; CPU bench and decision overhead measured')
json.dump(summary, open(f'{OUT}/s5_summary.json', 'w'), indent=1, default=float)
print(json.dumps({k: summary[k] for k in ('best_baseline', 'monte_carlo')}, indent=1, default=float))
print(T3[['Wh_req', 'sci', 'slo', 'Q', 'save_Wh_req', 'save_sci', 'p_sci']].round(4).to_string())

# ================================================================== FIGURES
PC = {p: OI['grey'] for p in BASE}; PC.update({'B0_cloud_L': OI['black'], 'B1_energy_greedy_Qfloor': OI['sky'], 'P': OI['orange'], 'P_defer': OI['verm'], 'Oracle': OI['green'],
                                               'B1_len_threshold': OI['purple'], 'B2_LinUCB': OI['blue'], 'B1_carbon_greedy': OI['yellow']})
def lab(ax, s): ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')
def clean(ax): ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
order = MAIN + ['Oracle']

# ---------------- Fig 7
fig, axs = plt.subplots(2, 2, figsize=(W_IN, 6.2)); plt.subplots_adjust(left=0.2, right=0.93, top=0.93, bottom=0.1, wspace=0.85, hspace=0.6)
ax = axs[0, 0]; y = np.arange(len(order))
ax.barh(y, [T3.loc[p, 'Wh_req'] for p in order], color=[PC[p] for p in order], xerr=np.array([[T3.loc[p, 'Wh_req'] - T3.loc[p, 'Wh_req_lo'], T3.loc[p, 'Wh_req_hi'] - T3.loc[p, 'Wh_req']] for p in order]).T,
        error_kw=dict(lw=0.7, capsize=1.5), height=0.7)
ax.set_yticks(y); ax.set_yticklabels([LBL[p] for p in order]); ax.invert_yaxis(); ax.set_xlabel('Energy per request (Wh, simulated)')
for i, p in enumerate(order): ax.text(T3.loc[p, 'Wh_req_hi'] * 1.03, i, f"{T3.loc[p, 'Wh_ktok']:.2f}", va='center', fontsize=6.5)
ax.text(1.0, 1.01, 'labels: Wh per 1,000 tokens', transform=ax.transAxes, ha='right', fontsize=6.5); ax.set_xlim(0, T3.Wh_req_hi.max() * 1.3); clean(ax); lab(ax, 'a')
ax = axs[0, 1]; scs = ['S-IN', 'S-MIX', 'S-DE', 'S-REV']; pols = ['B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer']; w = 0.26
SC2 = pd.concat([SC, CT[CT.grp == 'S-REV'].assign(scenario='S-REV', pool='autoscaled')], ignore_index=True)
for j, p in enumerate(pols):
    vals = [SC2[(SC2.scenario == s) & (SC2.pool == 'autoscaled') & (SC2.policy == p)].sci for s in scs]
    ax.bar(np.arange(len(scs)) + (j - 1) * w, [v.mean() for v in vals], w, yerr=[1.96 * v.std(ddof=1) / np.sqrt(len(v)) for v in vals], color=PC[p], label=LBL[p], error_kw=dict(lw=0.7, capsize=1.5))
ax.set_xticks(range(4)); ax.set_xticklabels(['S-IN\nall IN', 'S-MIX\nedge/fog IN\ncloud FR', 'S-DE\nall DE', 'S-REV\nedge/fog FR\ncloud IN'], fontsize=6.5); ax.set_ylabel('SCI (gCO$_2$e per request)'); ax.set_yscale('log')
ax.legend(frameon=False, fontsize=6, loc='lower center', bbox_to_anchor=(0.5, 1.03), ncol=2, handlelength=1, columnspacing=0.8); clean(ax); lab(ax, 'b')
ax = axs[1, 0]
CMP = os.path.join(os.path.dirname(OUT.rstrip('/')), '..', 's6', 'results', 'fig7c_comparison.csv')
SL = {'B0_cloud_L': 'B0 cloud-large', 'B2_LinUCB': 'B2 LinUCB', 'R_PEARL': 'PEARL-style router [rep.]', 'R_HYBRID': 'Hybrid-LLM router [rep.]',
      'R_NSGA': 'NSGA-II edge-cloud [rep.]', 'R_DRL': 'Actor-critic DRL [rep.]', 'P': 'P (joint)', 'P_defer': 'P+defer (joint)', 'Oracle': 'Clairvoyant bound'}
if os.path.exists(CMP):   # S6: same evaluation units (Azure conv+code, day 7, 5 seeds) for reproduced methods and ours
    cm = pd.read_csv(CMP); cm = cm[cm.method != BEST].set_index('method').loc[[k for k in SL if k in set(pd.read_csv(CMP).method)]]
    vals = {m: (cm[f'save_{m}_vs_best'].values, cm[f'save_{m}_vs_best_lo'].values, cm[f'save_{m}_vs_best_hi'].values) for m in ('Wh_req', 'sci')}
    labels = [SL[k] + ('' if cm.loc[k, 'meets_floor'] else ' \u2020') for k in cm.index]; note = 'Azure conv+code, day 7, 5 seeds'
else:
    comp_ = [p for p in MAIN if p != BEST] + ['Oracle']
    vals = {m: (T3.loc[comp_, f'save_{m}'].values, T3.loc[comp_, f'save_{m}_lo'].values, T3.loc[comp_, f'save_{m}_hi'].values) for m in ('Wh_req', 'sci')}
    labels = [LBL[p] + (' \u2020' if (T3.loc[p, 'Q'] < Q_MIN - 1e-4 or T3.loc[p, 'slo'] < 0.99) else '') for p in comp_]; note = 'all test days'
y = np.arange(len(labels))
for off, m, col, lb in ((-0.18, 'Wh_req', OI['blue'], 'energy'), (0.18, 'sci', OI['verm'], 'SCI')):
    v, lo, hi = vals[m]; ax.barh(y + off, v, 0.36, color=col, label=lb, xerr=np.array([v - lo, hi - v]), error_kw=dict(lw=0.6, capsize=1))
ax.axvline(0, color='black', lw=0.6); ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
ax.set_xscale('symlog', linthresh=50); ax.set_xlim(-800, 100); ax.set_xticks([-500, -50, 0, 50]); ax.set_xticklabels(['\u2212500', '\u221250', '0', '50'])
ax.set_xlabel(f'Saving vs best baseline ({LBL[BEST]}), % ({note})\n(symlog; \u2020 misses quality floor or 99% SLO; [rep.] reproduced)')
ax.legend(frameon=False, fontsize=6.5, loc='lower left'); clean(ax); lab(ax, 'c')
ax = axs[1, 1]
pts = {p: (T3.loc[p, 'Wh_req'], T3.loc[p, 'Q'], np.mean([np.percentile(r['d']['lat']['ttft'], 95) for r in main[p]])) for p in order}
def front(P):
    keys = list(P); nd = []
    for k in keys:
        if not any((P[j][0] <= P[k][0]) and (P[j][1] >= P[k][1]) and (P[j][2] <= P[k][2]) and P[j] != P[k] for j in keys): nd.append(k)
    return nd
def hv2(P, ref_):   # 2-D hypervolume in (energy, 1 - quality), minimisation, reference point ref_
    pts_ = sorted([(e, 1 - q) for e, q, _ in P.values() if e < ref_[0] and 1 - q < ref_[1]]); hv, prev = 0.0, ref_[1]
    for e, q in pts_:
        if q < prev: hv += (ref_[0] - e) * (prev - q); prev = q
    return hv
pol_ok = {p: v for p, v in pts.items() if p != 'Oracle'}; refp = (max(v[0] for v in pol_ok.values()) * 1.05, max(1 - v[1] for v in pol_ok.values()) * 1.05)
hv_b = hv2({p: v for p, v in pol_ok.items() if p in BASE}, refp); hv_all = hv2(pol_ok, refp)
sc_ = ax.scatter([v[0] for v in pts.values()], [v[1] for v in pts.values()], c=[v[2] for v in pts.values()], cmap='cividis', s=22, edgecolor='black', lw=0.4, zorder=3, norm=matplotlib.colors.LogNorm(vmin=0.2, vmax=60))
for p, v in pts.items():
    off = {'B0_cloud_L': (-4, -9, 'right'), 'B0_edge_S': (5, 2, 'left'), 'B1_energy_greedy_Qfloor': (4, 3, 'left'), 'P_defer': (-4, 4, 'right'), 'Oracle': (-4, -8, 'right'),
           'B1_energy_greedy': (5, -2, 'left'), 'B2_LinUCB': (5, -4, 'left'), 'B1_len_threshold': (-4, -9, 'right')}
    if p in off: ax.annotate(LBL[p] + (' (also latency-/carbon-greedy)' if p == 'B1_energy_greedy' else ''), (v[0], v[1]), xytext=off[p][:2], textcoords='offset points', fontsize=5.8, ha=off[p][2])
qm = QM[QM.policy == 'P_defer'].sort_values('Q_min'); ax.plot(qm.Wh_req, qm.Q, '--o', ms=2, color=OI['verm'], lw=0.8, label='P+defer, Q$_{min}$ 0.80/0.83/0.86 (conv day 6)')
ax.axhline(Q_MIN, color=OI['grey'], lw=0.6, ls=':'); ax.set_xscale('log'); ax.set_xlabel('Energy per request (Wh, log)'); ax.set_ylabel('Mean quality proxy')
cb = fig.colorbar(sc_, ax=ax, fraction=0.05, pad=0.02); cb.set_label('p95 TTFT (s)', fontsize=6.5); cb.ax.tick_params(labelsize=6.5)
ax.text(0.03, 0.2, f'hypervolume (E, 1\u2212Q)\nbaselines {hv_b:.4f}\n+ P+defer {hv_all:.4f}', transform=ax.transAxes, fontsize=5.8, ha='left')
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([0.01, 0.03, 0.1]); ax.set_xticklabels(['0.01', '0.03', '0.1'])
ax.legend(frameon=False, fontsize=5.8, loc='lower center', bbox_to_anchor=(0.5, 1.0)); clean(ax); lab(ax, 'd')
save(fig, FIG, 'Fig7'); summary['hypervolume'] = dict(baselines=hv_b, with_P_defer=hv_all, ref=refp, pareto_front=front(pol_ok))

# ---------------- Fig 8
fig, axs = plt.subplots(2, 2, figsize=(W_IN, 5.4)); plt.subplots_adjust(left=0.09, right=0.97, top=0.95, bottom=0.11, wspace=0.95, hspace=0.55)
ax = axs[0, 0]; cols = [OI['blue'], OI['sky'], OI['verm'], OI['orange']]
for c_, day in zip(cols, sorted({r['day'] for r in main['P_defer']})):
    hp = hourly([r for r in main['P_defer'] if r['day'] == day]); hb = hourly([r for r in main[BEST] if r['day'] == day])
    s = 100 * (1 - (hp['C'] / np.maximum(hp['n'], 1)).mean(0) / (hb['C'] / np.maximum(hb['n'], 1)).mean(0))
    ax.plot(range(24), s, color=c_, label=day.replace('azure2024_', '').replace('_', ' '), lw=0.9)
ax.axhline(0, color='black', lw=0.5); ax.set_xlabel('Hour of day (UTC)'); ax.set_ylabel(f'SCI saving vs {LBL[BEST]} (%)'); ax.set_xticks([0, 6, 12, 18, 23])
ax.legend(frameon=False, fontsize=6.5, ncol=2); clean(ax); lab(ax, 'a')
ax = axs[0, 1]; groups = [('Azure 2024\n(test days)', None), ('Azure 2023\n(cross-year)', XY), ('BurstGPT\n(cross-trace)', XT)]
comp_p = ['B0_cloud_L', 'B1_len_threshold', 'B1_energy_greedy_Qfloor']; w = 0.26
for j, cp in enumerate(comp_p):
    vals, errs = [], []
    for name, df in groups:
        if df is None:
            s = [100 * (1 - a / b) for a, b in zip(*paired(main['P_defer'], main[cp], 'sci'))]
        else:
            pp = df[df.policy == 'P_defer'].set_index(['day', 'seed']).sci; bb = df[df.policy == cp].set_index(['day', 'seed']).sci; k = pp.index.intersection(bb.index)
            s = list(100 * (1 - pp[k].values / bb[k].values))
        vals.append(np.mean(s)); bt = [rng.choice(s, len(s)).mean() for _ in range(NBOOT)]; errs.append([np.mean(s) - np.percentile(bt, 2.5), np.percentile(bt, 97.5) - np.mean(s)])
    ax.bar(np.arange(3) + (j - 1) * w, vals, w, yerr=np.array(errs).T, color=PC[cp], label='vs ' + LBL[cp], error_kw=dict(lw=0.6, capsize=1.5))
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups]); ax.set_ylabel('SCI saving of P+defer (%)'); ax.axhline(0, color='black', lw=0.5)
ax.legend(frameon=False, fontsize=6, loc='center right', bbox_to_anchor=(1.02, 0.42)); clean(ax); lab(ax, 'b')
ax = axs[1, 0]; ax2 = ax.twinx()
for p in ['B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer']:
    d_ = LD[LD.policy == p]; ax.plot(d_.load, d_.Wh_req, '-o', color=PC[p], ms=3, label=LBL[p]); ax2.plot(d_.load, 100 * d_.slo, ':s', color=PC[p], ms=2.5)
ax.set_xscale('log', base=2); ax.set_xticks([0.5, 1, 2, 4]); ax.set_xticklabels(['×0.5', '×1', '×2', '×4']); ax.set_yscale('log')
ax.set_xlabel('Load scaling (Azure conv day 6)'); ax.set_ylabel('Energy per request (Wh), solid'); ax2.set_ylabel('SLO attainment (%), dotted'); ax2.set_ylim(min(90, 100 * LD.slo.min() - 1), 100.5)
ax.legend(frameon=False, fontsize=6, loc='center left'); ax.spines['top'].set_visible(False); ax2.spines['top'].set_visible(False); lab(ax, 'c')
ax = axs[1, 1]; y = np.arange(len(TORN))
for i, r in enumerate(TORN.itertuples()):
    ax.barh(i, r.hi - base_s, left=base_s, color=OI['verm'] if r.kind == 'post hoc' else OI['purple'], height=0.6)
    ax.barh(i, r.lo - base_s, left=base_s, color=OI['sky'] if r.kind == 'post hoc' else OI['yellow'], height=0.6)
ax.axvline(base_s, color='black', lw=0.6); ax.set_yticks(y); ax.set_yticklabels([r.param for r in TORN.itertuples()], fontsize=6.5)
ax.set_xlabel(f'SCI saving vs {LBL[BEST]} (%)'); clean(ax); lab(ax, 'd')
ax.text(1.0, -0.32, 'blue/orange: −20%/+20% (post hoc); yellow/purple: low/high end of re-simulated sweep', transform=ax.transAxes, ha='right', fontsize=5.8)
save(fig, FIG, 'Fig8')

# ---------------- Fig 9
fig = plt.figure(figsize=(W_IN, 5.2)); gs = fig.add_gridspec(2, 2, left=0.1, right=0.9, top=0.94, bottom=0.09, wspace=0.45, hspace=0.55)
ax = fig.add_subplot(gs[0, 0]); dm = np.zeros((5, 3, 3)); pm = np.zeros((5, 3, 3))
for r in main['P_defer'] + sel('load', 'P_defer'): dm += np.array(r['d']['dmap']); pm += np.array(r['d']['pmap'])
tot_ = dm.sum(2); shareS = np.where(tot_ > 0, dm[:, :, 0] / np.maximum(tot_, 1), np.nan)
im = ax.imshow(shareS.T, origin='lower', cmap='cividis', vmin=0, vmax=1, aspect='auto')
MN, PN = ['S', 'M', 'L'], ['FP16', 'INT8', 'INT4']
for i in range(5):
    for j in range(3):
        if tot_[i, j] > 0:
            ax.text(i, j, f'{MN[int(dm[i, j].argmax())]}·{PN[int(pm[i, j].argmax())]}\n{int(tot_[i, j] / 1e3)}k', ha='center', va='center', fontsize=5.8,
                    color='white' if shareS[i, j] < 0.5 else 'black')
ax.set_xticks(range(5)); ax.set_xticklabels(['<256', '256–\n511', '512–\n1023', '1024–\n2047', '≥2048']); ax.set_yticks(range(3)); ax.set_yticklabels(['<0.33', '0.33–\n0.66', '>0.66'])
ax.set_xlabel('Prompt length (tokens)'); ax.set_ylabel('Max tier utilisation'); cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label('share to small model', fontsize=6.5); cb.ax.tick_params(labelsize=6.5); lab(ax, 'a')
ax = fig.add_subplot(gs[0, 1]); c8 = [r for r in R if r['grp'] == 'cont:cloud8' and r['policy'] == 'P_defer' and not r['kw'].get('tag')]; tn = sum(r['a']['tier_n'] for r in c8); sh = tn / tn.sum(1, keepdims=True)
ax.stackplot(range(24), sh.T, colors=[OI['green'], OI['orange'], OI['blue']], labels=['edge (IN grid)', 'fog (IN grid)', 'cloud (FR grid)'], alpha=0.85)
ax.set_xlim(0, 23); ax.set_ylim(0, 1); ax.set_xlabel('Hour of day (UTC)'); ax.set_ylabel('Share of requests\n(P+defer, cloud pool of 8)'); ax.set_xticks([0, 6, 12, 18, 23])
ax2 = ax.twinx(); Eh = sum((r['a']['Ed'] + r['a']['Ei']).sum(1) for r in c8); Ch = sum((r['a']['Cd'] + r['a']['Ci']).sum(1) for r in c8)
ax2.plot(range(24), Ch / (Eh / 3.6e6), color='black', lw=1.0, label='intensity of served energy')
ax2.set_ylabel('gCO$_2$e kWh$^{-1}$'); ax2.set_ylim(0, None); h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=5.8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2); lab(ax, 'b')
ax = fig.add_subplot(gs[1, 0]); dn = sum(r['a']['defer_n'] for r in main['P_defer']) / len(main['P_defer']); dg = sum(r['a']['defer_saved_g'] for r in main['P_defer']) / len(main['P_defer'])
ax.bar(range(24), dn, color=OI['sky']); ax.set_xlabel('Hour of day (UTC)'); ax.set_ylabel('Deferred requests per run-hour'); ax.set_xticks([0, 6, 12, 18, 23])
ax2 = ax.twinx(); ax2.plot(range(24), dg, color=OI['verm'], lw=1); ax2.set_ylabel('Carbon saved by deferral (g)', color=OI['verm']); ax.spines['top'].set_visible(False); lab(ax, 'c')
ax = fig.add_subplot(gs[1, 1]); pl_ = ['B0_cloud_L', 'B0_latency_greedy', 'B1_energy_greedy_Qfloor', 'B2_LinUCB', 'P_defer']
for k_, (met, slo_v, xo) in enumerate([('ttft', SLO['ttft_s'], 0), ('tpot', SLO['tpot_s'], 1)]):
    for j, p in enumerate(pl_):
        v = np.concatenate([r['d']['lat'][met] for r in main[p]]); q = np.percentile(v, [50, 95, 99]) / slo_v
        xx = xo * 6 + j; ax.plot([xx, xx], [q[0], q[2]], color=PC[p], lw=1.2); ax.plot(xx, q[0], 'o', color=PC[p], ms=3); ax.plot(xx, q[1], '_', color=PC[p], ms=7, mew=1.5); ax.plot(xx, q[2], 'v', color=PC[p], ms=3)
ax.axhline(1, color='black', lw=0.6, ls='--'); ax.set_xticks([2, 8]); ax.set_xticklabels([f"TTFT (SLO {SLO['ttft_s']} s)", f"TPOT (SLO {SLO['tpot_s']} s)"]); ax.set_ylabel('Latency / SLO (p50 ●, p95 –, p99 ▼)')
for j, p in enumerate(pl_): ax.plot([], [], color=PC[p], label=LBL[p])
ax.legend(frameon=False, fontsize=5.6, loc='upper left', bbox_to_anchor=(0, 1.05)); ax.set_ylim(0, None); clean(ax); lab(ax, 'd')
save(fig, FIG, 'Fig9')

# ---------------- Fig 10
fig = plt.figure(figsize=(W_IN, 5.4)); gs = fig.add_gridspec(2, 6, left=0.1, right=0.98, top=0.94, bottom=0.1, wspace=1.6, hspace=0.6)
d3 = pd.read_csv(f'{RES4}/d3_heldout_predictions.csv'); cal = json.load(open(f'{RES4}/calibration_report.json'))
ax = fig.add_subplot(gs[0, 0:2]); ax.loglog(d3.e_tok_reported, d3.e_tok_loglin, 'o', ms=2, color=OI['blue'], alpha=0.6, mew=0)
lim = [d3[['e_tok_reported', 'e_tok_loglin']].min().min() * 0.8, d3[['e_tok_reported', 'e_tok_loglin']].max().max() * 1.2]; ax.plot(lim, lim, color='black', lw=0.6)
c3 = cal['loglinear_leave_family_out']; ax.set_xlabel('Reported J/token (D3)'); ax.set_ylabel('Modelled J/token\n(leave-family-out)')
ax.text(0.03, 0.97, f"MAPE {c3['MAPE_pct']:.1f}%\nR² {c3['R2']:.2f}\nBA bias {c3['BA_bias_log']:+.3f} (log)\nLoA [{c3['BA_LoA_log'][0]:.2f}, {c3['BA_LoA_log'][1]:.2f}]", transform=ax.transAxes, va='top', fontsize=5.8)
clean(ax); lab(ax, 'a')
d4 = pd.read_csv(f'{RES4}/d4_runs.csv'); pred4 = np.zeros(len(d4))
for lg in d4.lang.unique():
    tr = d4.lang != lg; Pe = (d4.E[tr] * d4.t_s[tr]).sum() / (d4.t_s[tr] ** 2).sum(); pred4[~tr] = Pe * d4.t_s[~tr]
ax = fig.add_subplot(gs[0, 2:4]); ax.loglog(d4.E, pred4, 'o', ms=1.5, color=OI['orange'], alpha=0.4, mew=0)
lim = [max(1e-2, min(d4.E.min(), pred4.min()) * 0.8), max(d4.E.max(), pred4.max()) * 1.2]; ax.plot(lim, lim, color='black', lw=0.6)
c4 = cal['D4_time_to_energy_leave_language_out']; ax.set_xlabel('Reported package energy (J, D4)'); ax.set_ylabel('Modelled J\n(leave-language-out)')
ax.text(0.03, 0.97, f"MAPE {c4['MAPE_pct']:.1f}%\nR² {c4['R2']:.2f}\nBA bias {c4['BA_bias_log']:+.3f} (log)", transform=ax.transAxes, va='top', fontsize=5.8); clean(ax)
ax = fig.add_subplot(gs[0, 4:6]); lo, md_, hi = np.percentile(bandS, [2.5, 50, 97.5], axis=0)
ax.fill_between(range(24), lo, hi, color=tint_ if (tint_ := '#f5c9b0') else None, label='95% MC band'); ax.plot(range(24), md_, color=OI['verm'], lw=1, label='median')
ax.axhline(0, color='black', lw=0.5); ax.set_xlabel('Hour of day (UTC)'); ax.set_ylabel(f'SCI saving vs\n{LBL[BEST]} (%)'); ax.set_xticks([0, 6, 12, 18, 23])
ax.text(0.03, 0.03, f"day total: {MC['sci_saving_vs_best']['median']:.1f}% [{MC['sci_saving_vs_best']['ci95'][0]:.1f}, {MC['sci_saving_vs_best']['ci95'][1]:.1f}]", transform=ax.transAxes, fontsize=5.8)
ax.legend(frameon=False, fontsize=5.8, loc='upper right'); clean(ax); lab(ax, 'b')
ax = fig.add_subplot(gs[1, 0:3]); pols = ['B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer']; xt, xl = [], []; w = 0.8
for j, p in enumerate(pols):
    c = comp(main[p])
    for t in range(3):
        x0 = j * 4 + t; dyn = c['Cd'][t] / c['n']; idl = c['Ci'][t] / c['n']; emb = c['Ce'][t] / c['n']
        ax.bar(x0, dyn, w, color=OI['blue']); ax.bar(x0, idl, w, bottom=dyn, color=OI['sky']); ax.bar(x0, emb, w, bottom=dyn + idl, color=OI['grey'])
        xt.append(x0); xl.append(TIERS[t])
    ax.text(j * 4 + 1, -0.22, LBL[p], transform=ax.get_xaxis_transform(), ha='center', fontsize=6.3)
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=6, rotation=0); ax.set_ylabel('gCO$_2$e per request (S-MIX)'); ax.set_yscale('symlog', linthresh=1e-4); ax.set_ylim(0, 0.3)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c_, label=l_) for c_, l_ in [(OI['blue'], 'operational, dynamic'), (OI['sky'], 'operational, idle'), (OI['grey'], 'embodied (placeholder)')]], frameon=False, fontsize=5.8, loc='upper left')
clean(ax); lab(ax, 'c')
ax = fig.add_subplot(gs[1, 3:6]); ab = pd.DataFrame(abl_rows).sort_values('delta_vs_full_sci'); y = np.arange(len(ab))
ax.barh(y, ab.delta_vs_full_sci, xerr=np.array([ab.delta_vs_full_sci - ab.delta_vs_full_sci_lo, ab.delta_vs_full_sci_hi - ab.delta_vs_full_sci]), color=OI['purple'], height=0.65, error_kw=dict(lw=0.6, capsize=1))
for i, r in enumerate(ab.itertuples()):
    if r.p_vs_full_sci_holm < 0.05: ax.text(max(r.delta_vs_full_sci_hi, 0) + 1, i, '*', va='center', fontsize=7)
ax.axvline(0, color='black', lw=0.6); ax.set_yticks(y); ax.set_yticklabels([a_.replace('abl:', '').replace('_', ' ') for a_ in ab.policy], fontsize=6.3)
ax.set_xlabel('SCI change vs full P+defer (%)\n(* Holm P < 0.05)'); ax.set_xscale('symlog', linthresh=10)
ax.text(0.98, 0.02, f"decision overhead: {overhead['P_defer_us_per_req']:.2f} µs/req (measured)", transform=ax.transAxes, ha='right', fontsize=5.8); clean(ax); lab(ax, 'd')
save(fig, FIG, 'Fig10')
json.dump(summary, open(f'{OUT}/s5_summary.json', 'w'), indent=1, default=float)

# ------------------------------------------------------------------ Table 2 (datasets, sources, splits)
T2 = [('D1 Azure LLM inference trace 2024 (conv, code)', 'github.com/Azure/AzurePublicDataset, release dataset-llm-2024', 'CC-BY-4.0',
       '27,303,999 conv; 16,803,695 code', 'workload (arrivals, n_in, n_out)', 'days 1–4 train, day 5 validation, days 6–7 test', 'none (token counts)'),
      ('D1 Azure LLM inference trace 2023 (conv)', 'github.com/Azure/AzurePublicDataset, git 77ed9f0', 'CC-BY-4.0', '19,366 (1 h)', 'cross-year test', 'test only', 'none'),
      ('D2 BurstGPT', 'github.com/HPMLL/BurstGPT, main', 'CC-BY-4.0', '1,404,294 (61 days)', 'cross-trace test', '7 evenly spaced days, test only', 'none'),
      ('D3 ML.ENERGY Leaderboard', 'github.com/ml-energy/leaderboard, git 2bdd007', 'no licence file (analysed in place)', '565 configs, 27 models', 'per-token energy calibration', 'leave-one-family-out', 'reported (GPU, measured by the source)'),
      ('D4 Energy-Languages', 'github.com/greensoftwarelab/Energy-Languages', 'see repository', '4,476 runs, 28 languages', 'time-to-energy validation', 'leave-one-language-out', 'reported (RAPL, by the source)'),
      ('D5 OWID energy data', 'github.com/owid/energy-data, master', 'CC-BY-4.0', 'IN, FR, DE 2025', 'grid carbon intensity', 'n/a', 'reported'),
      ('CPU micro-benchmark', 'this work (S4)', 'this work', '34.7 M-parameter decoder, 4 threads', 'prefill/decode ratio r_p', 'n/a', 'measured (CPU time only)')]
pd.DataFrame(T2, columns=['Dataset', 'Source / version', 'Licence', 'Records', 'Role', 'Split', 'Energy label']).to_csv(f'{OUT}/table2.csv', index=False)
print('done')
