"""S4 step 5: dry run of B0, B1, MILP oracle and the proposed method on one day of D1 (Azure 2024 conversation, validation day)."""
import sys, json, time, resource, numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import milp, LinearConstraint, Bounds
sys.path.insert(0, sys.argv[1]); CLEAN, RES = sys.argv[2:4]
from config import *; from energy_model import EnergyModel; from predictor import LengthPredictor, features; from simulator import Sim, J_PER_KWH
t0 = time.time(); rep = {}
em = EnergyModel(f'{RES}/calibration_report.json'); opts = em.table()
pd.DataFrame(opts).to_csv(f'{RES}/option_table.csv', index=False); rep['roofline_calibration_eta'] = em.eta
df = pd.read_parquet(f'{CLEAN}/azure2024_conv.parquet', columns=['ts', 'n_in', 'n_out', 'split'])
lp = LengthPredictor().fit(df[df.split == 'train'])
day = df[df.split == 'val'].reset_index(drop=True); del df
X = features(day); pr = lp.predict(X)
day['q50'], day['q90'] = pr[0.5], pr[0.9]
rep['predictor_val'] = {'coverage_q50': float(np.mean(day.n_out <= day.q50)), 'coverage_q90': float(np.mean(day.n_out <= day.q90)),
                        'MAE_q50_tokens': float(np.mean(np.abs(day.n_out - day.q50))), 'n': len(day)}
rng = np.random.default_rng(1); day['tol'] = rng.random(len(day)) < DELAY_TOLERANT_SHARE
mins = []
for m, g in day.groupby(day.ts.dt.floor('min')):
    mins.append((m.hour + m.minute / 60, dict(n_in=g.n_in.values.astype(float), n_out=g.n_out.values.astype(float), q90=g.q90.values, tol=g.tol.values)))
rep['minutes'] = len(mins); results = []
for scen in ('S-MIX',):
    for pol, dfr in [('B0_cloud_L', False), ('B0_edge_S', False), ('B0_latency_greedy', False), ('B1_len_threshold', False),
                     ('B1_energy_greedy', False), ('B1_carbon_greedy', False), ('B1_fixed_deferral', True), ('P', False), ('P', True)]:
        s = Sim(opts, scen)
        if pol == 'B1_fixed_deferral':
            r = s.run(mins, 'B1_fixed_deferral', defer=True); r['policy'] = 'B1_fixed_deferral(4h)+cloud_L'
        else: r = s.run(mins, pol, defer=dfr)
        r['scenario'] = scen; results.append(r); print(r['policy'], f"{r['Wh_per_request']:.3f} Wh/req  SLO {r['SLO_attainment']:.3f}  Q {r['mean_quality']:.3f}  {time.time()-t0:.0f}s", flush=True)
# MILP oracle (perfect information, capacity + mean-quality constraints, no queueing) on 3 sample minutes vs P's choices
s = Sim(opts, 'S-MIX'); orc = []
for mi in (300, 720, 1140):
    hour, d = mins[mi]; n = len(d['n_in'])
    E, C, ttft, feas = s.estimate(d['n_in'], d['n_out'], np.zeros(3), hour)
    J = E / E.mean() + C / C.mean()
    idx = [(i, k) for i in range(n) for k in range(s.K) if feas[i, k]]; V = len(idx)
    ii = np.array([a for a, _ in idx]); kk = np.array([b for _, b in idx])
    cost = J[ii, kk]
    rows = [sparse.csr_matrix((np.ones(V), (ii, np.arange(V))), shape=(n, V))]          # assignment: sum_k x_ik = 1
    lb, ub = [np.ones(n)], [np.ones(n)]
    rows.append(sparse.csr_matrix(-s.Q[kk][None, :])); lb.append([-np.inf]); ub.append([-Q_MIN * n])   # mean quality >= Q_min
    for t in range(3):
        w = np.where(s.tidx[kk] == t, d['n_out'][ii] * s.dsp[kk] / 60.0, 0.0)
        rows.append(sparse.csr_matrix(w[None, :])); lb.append([-np.inf]); ub.append([0.95 * s.n_dev[t]])  # tier capacity
    A = sparse.vstack(rows); st = time.time()
    sol = milp(cost, constraints=LinearConstraint(A, np.concatenate(lb), np.concatenate(ub)), integrality=np.ones(V), bounds=Bounds(0, 1), options=dict(time_limit=120))
    xs = np.round(sol.x) if sol.x is not None else np.zeros(V)
    E_or = float((E[ii, kk] * xs).sum())
    # proposed policy's dual-ascent choices on the same minute (fresh multipliers, 50 iterations, perfect lengths for parity)
    lamQ = 0.0
    for _ in range(200):
        sc = np.where(feas, J - lamQ * s.Q, np.inf); ch = np.argmin(sc, 1); lamQ = max(0.0, lamQ + 2.0 * (Q_MIN - s.Q[ch].mean()))
    E_p = float(E[np.arange(n), ch].sum())
    orc.append(dict(minute=mi, requests=n, status=sol.message, oracle_Wh_per_req=E_or / J_PER_KWH * 1e3 / n, P_Wh_per_req=E_p / J_PER_KWH * 1e3 / n, P_mean_Q=float(s.Q[ch].mean()), solve_s=round(time.time() - st, 1)))
rep['milp_oracle_sample_minutes'] = orc; rep['results'] = results
rep['_run'] = dict(wall_s=round(time.time() - t0, 1), peak_rss_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
json.dump(rep, open(f'{RES}/dryrun_report.json', 'w'), indent=1, default=float)
pd.DataFrame(results).to_csv(f'{RES}/dryrun_results.csv', index=False)
print(json.dumps({k: v for k, v in rep.items() if k != 'results'}, indent=1, default=float))
