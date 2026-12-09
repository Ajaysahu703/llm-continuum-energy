"""S6: reproduce published decision methods on the same traces, energy model, SLOs and quality floor as S5.
Each method is tuned or trained on test day 6 of a trace and evaluated on day 7 (5 seeds), so no method sees its
evaluation day.  Usage: python -I compare6.py CACHE RES4 OUT
Reproduced (all re-implemented from the papers' descriptions, not from their code):
  R_PEARL   - energy-budgeted router: highest-quality option whose predicted energy fits a per-request budget
              (Chadli, Botterweck & Saber, FGCS 2025, PEARL); budget tuned to the quality floor.
  R_HYBRID  - two-model difficulty-threshold router, small vs large (Ding et al., ICLR 2024, Hybrid LLM; also the
              RouteLLM family); threshold tuned to the quality floor.
  R_NSGA    - NSGA-II-tuned threshold router across edge and cloud using a complexity score and edge load
              (Yu, Goudarzi & Toosi 2025; NSGA-II placement as in Dogani et al. 2024 and Mokni & Yassa 2024).
  R_DRL     - deep-RL offloading: actor-critic policy over all (tier, model, precision) options from request,
              load, time and carbon state (Goudarzi, Palaniswami & Buyya, IEEE TMC 2023; PPO-style as in DPTO 2023).
Every number produced here is simulated."""
import sys, os, json, pickle, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 's5', 'code'))
import config
from energy_model import EnergyModel
from sim5 import Sim5
CACHE, RES4, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
Q_MIN = config.Q_MIN; SLO = config.SLO
opts = EnergyModel(f'{RES4}/calibration_report.json').table()
TRACES = {'azure2024_conv': (41.0, 928.0), 'azure2024_code': (8.0, 1930.0)}
load = lambda day, seed: pickle.load(open(f'{CACHE}/{day}_s{seed}.pkl', 'rb'))
def run(day, seed, fn, mins=None):
    med = TRACES['azure2024_code' if 'code' in day else 'azure2024_conv']
    s = Sim5(opts, seed=seed, med_nout=med[0], med_nin=med[1], ext=fn)
    return s.run(mins if mins is not None else load(day, seed), 'EXT')
def summ(r):
    a = {k: np.asarray(v, float) for k, v in r['acc'].items()}; n = a['n'].sum()
    return dict(Wh_req=(a['Ed'].sum() + a['Ei'].sum()) / 3600 / n, sci=(a['Cd'].sum() + a['Ci'].sum() + a['Ce'].sum()) / n,
                slo=a['slo'].sum() / n, Q=a['Q'].sum() / n, ttft_p95=float(np.percentile(r['lat']['ttft'], 95)) if r['lat']['ttft'] else np.nan,
                tiers=(a['tier_n'].sum(0) / n).round(4).tolist(), dec_us=r['decision_us_per_req'])
def idx(sim, t, m, q, c=0): return sim._find(t, m, q, c)

# ---------------------------------------------------------------- method definitions
def pearl(budget_J):
    def fn(x):
        E, feas, Qe, fb = x['E'], x['feas'], x['Qe'], x['fb']
        ok = feas & (E <= budget_J)
        best_q = np.where(ok, Qe[None, :] - 1e-9 * E, -np.inf)          # max quality, ties -> lower energy
        minE = np.argmin(np.where(feas, E, np.inf), 1)
        return np.where(ok.any(1), np.argmax(best_q, 1), np.where(x['anyf'], minE, fb))
    return fn
def hybrid(thr):
    def fn(x):
        sim = x['sim']; s_, l_ = idx(sim, 'cloud', 'S', 'FP16'), idx(sim, 'cloud', 'L', 'INT8')
        c = np.log1p(x['n_in']) + np.log1p(x['q50'])                    # difficulty proxy (no per-query quality labels)
        return np.where(c < thr, s_, l_)
    return fn
def nsga_rule(t1, t2, theta):
    def fn(x):
        sim = x['sim']; c = np.log1p(x['n_in']) + np.log1p(x['q50'])
        e_, f_, m_, l_ = idx(sim, 'edge', 'S', 'INT4'), idx(sim, 'fog', 'S', 'INT8'), idx(sim, 'cloud', 'M', 'FP16'), idx(sim, 'cloud', 'L', 'INT8')
        small = e_ if x['rho'][0] < theta else f_
        return np.where(c < t1, small, np.where(c < max(t1, t2), m_, l_))
    return fn
def bisect(make, lo, hi, day, seed, mins, increasing=True, it=12):
    """Find the parameter where mean quality just meets Q_MIN on the tuning day (quality monotone in the parameter)."""
    for _ in range(it):
        mid = (lo + hi) / 2; q = summ(run(day, seed, make(mid), mins))['Q']
        if (q >= Q_MIN) == increasing: hi = mid
        else: lo = mid
    return hi if increasing else lo

# ---------------------------------------------------------------- DRL (actor-critic, one decision per request)
import torch, torch.nn as nn
torch.set_num_threads(2)
class AC(nn.Module):
    def __init__(s, d, K):
        super().__init__(); s.b = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()); s.pi = nn.Linear(64, K); s.v = nn.Linear(64, 1)
    def forward(s, x): h = s.b(x); return s.pi(h), s.v(h).squeeze(-1)
def state(x):
    sim = x['sim']; n = len(x['n_in']); h = x['hour']
    It = sim.I_t(h) / 700.0
    return np.column_stack([np.log1p(x['n_in']) / 8, np.log1p(x['q50']) / 6, np.log1p(x['q90']) / 6, np.tile(x['rho'], (n, 1)),
                            np.full(n, np.sin(2 * np.pi * h / 24)), np.full(n, np.cos(2 * np.pi * h / 24)), np.tile(It, (n, 1))]).astype(np.float32)
def train_drl(day, seed, lam_q, epochs=3, sample=1500, lr=3e-3):
    mins = load(day, seed); med = TRACES['azure2024_code' if 'code' in day else 'azure2024_conv']
    sim = Sim5(opts, seed=seed, med_nout=med[0], med_nin=med[1]); K = sim.K; net = AC(11, K); opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(seed); Eref = Cref = None
    for ep in range(epochs):
        for mi in rng.permutation(len(mins))[:400]:
            hour, d = mins[mi]; n = len(d['n_in'])
            if n == 0: continue
            sel = rng.choice(n, min(n, sample), replace=False)
            n_in, n_out, q50, q90, q95 = (d[k][sel] for k in ('n_in', 'n_out', 'q50', 'q90', 'q95'))
            tau = np.maximum(64.0, q95); rho = np.full(3, 0.1)
            dec_l = np.where(sim.cap, np.minimum(q90[:, None], tau[:, None]), q90[:, None])
            _, _, ttft = sim.est(n_in, dec_l, rho, hour)
            feas = (ttft <= SLO['ttft_s']) & (sim.tpot <= SLO['tpot_s'])
            tl = np.where(sim.cap, np.minimum(n_out[:, None], tau[:, None]), n_out[:, None])
            E, C, _ = sim.est(n_in, tl, rho, hour)                         # realised (true-length) outcome as reward
            if Eref is None: Eref, Cref = E.mean(), C.mean()
            Qr = sim.Qb[None, :] - sim.kappa * (sim.cap[None, :] & (n_out > tau)[:, None])
            R = -(E / Eref + C / Cref) + lam_q * (Qr - Q_MIN) - 5.0 * (~feas)
            X = torch.tensor(state(dict(sim=sim, n_in=n_in, q50=q50, q90=q90, rho=rho, hour=hour)))
            logits, v = net(X); logits = logits.masked_fill(torch.tensor(~feas), -1e9)
            dist = torch.distributions.Categorical(logits=logits); a = dist.sample()
            r = torch.tensor(R[np.arange(len(sel)), a.numpy()], dtype=torch.float32)
            adv = (r - v).detach()
            loss = -(dist.log_prob(a) * adv).mean() + 0.5 * ((r - v) ** 2).mean() - 0.01 * dist.entropy().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    def fn(x):
        with torch.no_grad():
            lg, _ = net(torch.tensor(state(x))); lg = lg.masked_fill(torch.tensor(~x['feas']), -1e9)
        return np.where(x['anyf'], lg.argmax(1).numpy(), x['fb'])
    return fn

# ---------------------------------------------------------------- tune on day 6, evaluate on day 7
res = dict(tuning={}, eval=[])
t0 = time.time()
for tr in TRACES:
    d6, d7 = f'{tr}_day6', f'{tr}_day7'
    m6 = load(d6, 1); sub = m6[::10]                                        # every 10th minute for tuning speed
    # PEARL: larger budget -> higher quality
    b = bisect(pearl, 1.0, 400.0, d6, 1, sub, increasing=True); res['tuning'][f'{tr}|R_PEARL'] = dict(budget_J=b)
    # Hybrid LLM: larger threshold -> more to small -> lower quality
    th = bisect(hybrid, 4.0, 18.0, d6, 1, sub, increasing=False); res['tuning'][f'{tr}|R_HYBRID'] = dict(threshold=th)
    # NSGA-II on (energy, 1 - Q, p95 TTFT)
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize
    class Prob(ElementwiseProblem):
        def __init__(s): super().__init__(n_var=3, n_obj=3, xl=np.array([3.0, 3.0, 0.1]), xu=np.array([16.0, 18.0, 0.95]))
        def _evaluate(s, z, out, *a, **k):
            m = summ(run(d6, 1, nsga_rule(*z), sub)); out['F'] = [m['Wh_req'], 1 - m['Q'], m['ttft_p95']]
    algo = NSGA2(pop_size=20); r_ = minimize(Prob(), algo, ('n_gen', 12), seed=1, verbose=False)
    F, Xs = r_.F, r_.X; okq = (1 - F[:, 1]) >= Q_MIN
    pick = int(np.argmin(np.where(okq, F[:, 0], np.inf))) if okq.any() else int(np.argmin(F[:, 1]))
    res['tuning'][f'{tr}|R_NSGA'] = dict(t1=float(Xs[pick][0]), t2=float(Xs[pick][1]), theta=float(Xs[pick][2]), front_size=len(F), feasible=bool(okq.any()),
                                         front=[dict(Wh=float(f[0]), Q=float(1 - f[1]), ttft95=float(f[2])) for f in F])
    # DRL: outer search on the quality multiplier so the trained policy meets the floor on day 6
    drl, lam_used = None, None
    for lam in (2.0, 5.0, 10.0, 20.0, 40.0, 80.0):
        f_ = train_drl(d6, 1, lam); q = summ(run(d6, 1, f_, sub))['Q']
        res['tuning'].setdefault(f'{tr}|R_DRL', {})[f'lam={lam}'] = q
        drl, lam_used = f_, lam
        if q >= Q_MIN: break
    res['tuning'][f'{tr}|R_DRL']['lam_used'] = lam_used
    print(tr, 'tuned', round(time.time() - t0), 's', flush=True)
    for seed in range(1, 6):
        m7 = load(d7, seed)
        for name, fn in (('R_PEARL', pearl(b)), ('R_HYBRID', hybrid(th)), ('R_NSGA', nsga_rule(*Xs[pick])), ('R_DRL', drl)):
            res['eval'].append(dict(trace=tr, day=d7, seed=seed, method=name, **summ(run(d7, seed, fn, m7))))
    print(tr, 'evaluated', round(time.time() - t0), 's', flush=True)
    json.dump(res, open(f'{OUT}/compare6_runs.json', 'w'), indent=1, default=float)
res['_run'] = dict(wall_s=round(time.time() - t0, 1))
json.dump(res, open(f'{OUT}/compare6_runs.json', 'w'), indent=1, default=float)
print('done')
