"""S5 prep: per trace and seed, train the length predictor on training days, conformally recalibrate on the validation
day, predict test days, and cache minute-level arrays. Also prepares cross-trace (BurstGPT) and cross-year (Azure 2023) days."""
import sys, os, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from predictor import LengthPredictor, features
from config import DELAY_TOLERANT_SHARE
CLEAN, CACHE, RES = sys.argv[1:4]; SEEDS = [int(s) for s in sys.argv[4].split(',')]
os.makedirs(CACHE, exist_ok=True); calib = {}
def conformal_factor(y, q, target):      # multiplicative factor on the quantile so empirical coverage hits target
    r = np.log1p(y) - np.log1p(q); return float(np.exp(np.quantile(r, target)))
def minutes(day, seed, t0=None):
    rng = np.random.default_rng(seed); day = day.copy(); day['tol'] = rng.random(len(day)) < DELAY_TOLERANT_SHARE
    key = day.ts.dt.floor('min') if t0 is None else day.ts
    out = []
    for m, g in day.groupby(key):
        out.append((m.hour + m.minute / 60, dict(n_in=g.n_in.values.astype(float), n_out=g.n_out.values.astype(float),
                    q50=g.q50.values, q90=g.q90.values, q95=g.q95.values, tol=g.tol.values)))
    return out
for trace in ('azure2024_conv', 'azure2024_code'):
    df = pd.read_parquet(f'{CLEAN}/{trace}.parquet', columns=['ts', 'n_in', 'n_out', 'split'])
    tr, va = df[df.split == 'train'], df[df.split == 'val'].sample(400000, random_state=0).sort_values('ts')
    te = df[df.split == 'test']; days = sorted(te.ts.dt.floor('D').unique())
    for seed in SEEDS:
        lp = LengthPredictor((0.5, 0.9, 0.95)).fit(tr, seed=seed)
        pv = lp.predict(features(va)); cf = {q: conformal_factor(va.n_out.values, pv[q], q) for q in (0.5, 0.9, 0.95)}
        for di, dday in enumerate(days):
            d = te[te.ts.dt.floor('D') == dday].reset_index(drop=True); p = lp.predict(features(d))
            for q, col in ((0.5, 'q50'), (0.9, 'q90'), (0.95, 'q95')): d[col] = p[q] * cf[q]
            cov = {col: float(np.mean(d.n_out <= d[col])) for col in ('q50', 'q90', 'q95')}
            calib[f'{trace}|day{di+6}|seed{seed}'] = dict(conformal_factor=cf, test_coverage=cov, MAE_q50=float(np.mean(np.abs(d.n_out - d.q50))), n=len(d))
            pickle.dump(minutes(d, seed), open(f'{CACHE}/{trace}_day{di+6}_s{seed}.pkl', 'wb'))
            print(trace, di + 6, seed, cov, flush=True)
        if trace == 'azure2024_conv':
            # cross-trace: model trained on Azure conversation applied to BurstGPT (7 evenly spaced days); cross-year: Azure 2023 conversation
            b = pd.read_parquet(f'{CLEAN}/burstgpt.parquet'); b['ts'] = pd.Timestamp('2023-01-01', tz='UTC') + pd.to_timedelta(b.t_s, unit='s')
            for k, dd in enumerate(np.linspace(3, 57, 7).astype(int)):
                d = b[(b.t_s >= dd * 86400) & (b.t_s < (dd + 1) * 86400)].reset_index(drop=True)
                p = lp.predict(features(d))
                for q, col in ((0.5, 'q50'), (0.9, 'q90'), (0.95, 'q95')): d[col] = p[q] * cf[q]
                calib[f'burstgpt|day{dd}|seed{seed}'] = dict(test_coverage={c: float(np.mean(d.n_out <= d[c])) for c in ('q50', 'q90', 'q95')}, n=len(d))
                pickle.dump(minutes(d, seed), open(f'{CACHE}/burstgpt_day{dd}_s{seed}.pkl', 'wb'))
            a = pd.read_parquet(f'{CLEAN}/azure2023_conv.parquet'); p = lp.predict(features(a))
            for q, col in ((0.5, 'q50'), (0.9, 'q90'), (0.95, 'q95')): a[col] = p[q] * cf[q]
            calib[f'azure2023_conv|seed{seed}'] = dict(test_coverage={c: float(np.mean(a.n_out <= a[c])) for c in ('q50', 'q90', 'q95')}, n=len(a))
            pickle.dump(minutes(a, seed), open(f'{CACHE}/azure2023_conv_s{seed}.pkl', 'wb'))
    del df, tr, te
json.dump(calib, open(f'{RES}/predictor_calibration.json', 'w'), indent=1)
