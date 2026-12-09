"""S4 step 3: calibrate the decode energy-per-token model on ML.ENERGY (D3, held-out models) and
validate a CPU-time-to-energy model on Energy-Languages (D4, held-out languages).
All energies here are 'reported' (D3, D4) or 'modelled' (fitted predictions)."""
import json, glob, sys, os, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
import lightgbm as lgb
DATA, OUT = sys.argv[1:3]
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    mape = float(np.mean(np.abs(p - y) / y) * 100); r2 = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    lr = np.log(p / y); return dict(MAPE_pct=round(mape, 2), R2=round(r2, 3), BA_bias_log=round(float(lr.mean()), 3),
                                    BA_LoA_log=[round(float(lr.mean() - 1.96 * lr.std()), 3), round(float(lr.mean() + 1.96 * lr.std()), 3)], n=len(y))
# ---------------- D3 ----------------
rows = []
for f in glob.glob(f'{DATA}/leaderboard/public/data/models/*.json'):
    d = json.load(open(f))
    if d['task'] not in ('lm-arena-chat', 'gpqa', 'sourcegraph-fim'): continue
    for c in d['configurations']:
        rows.append(dict(model=d['model_id'], task=d['task'], P_total=d['total_params_billions'], P_act=d['activated_params_billions'],
                         prec=d['weight_precision'], gpu=c['gpu_model'], ngpu=c['num_gpus'], batch=c['avg_batch_size'],
                         e_tok=c['energy_per_token_joules'], power=c['avg_power_watts'], itl_ms=c['median_itl_ms'], out_len=c['avg_output_len']))
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/d3_llm_configs.csv', index=False)
X = pd.DataFrame({'lPact': np.log(df.P_act), 'lPtot': np.log(df.P_total), 'lb': np.log(df.batch), 'lngpu': np.log(df.ngpu),
                  'fp8': (df.prec == 'fp8') * 1.0, 'mxfp4': (df.prec == 'mxfp4') * 1.0, 'b200': (df.gpu == 'B200') * 1.0,
                  'gpqa': (df.task == 'gpqa') * 1.0, 'fim': (df.task == 'sourcegraph-fim') * 1.0})
y = np.log(df.e_tok)
# group by base model family (strip -FP8 / Thinking / Instruct suffix variants share weights) -> no leakage across variants
fam = df.model.str.replace(r'-FP8$', '', regex=True).str.replace(r'-(Thinking|Instruct)-2507', '', regex=True)
pred_lin, pred_gbm = np.zeros(len(df)), np.zeros(len(df))
for g in fam.unique():
    tr, te = fam != g, fam == g
    pred_lin[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10, verbose=-1).fit(X[tr], y[tr])
    pred_gbm[te] = m.predict(X[te])
full = LinearRegression().fit(X, y)
res = {'D3_n_configs': len(df), 'D3_n_models': int(df.model.nunique()), 'D3_n_families_heldout': int(fam.nunique()),
       'loglinear_leave_family_out': metrics(df.e_tok, np.exp(pred_lin)),
       'lightgbm_leave_family_out': metrics(df.e_tok, np.exp(pred_gbm)),
       'loglinear_coefficients_full_fit': {k: round(float(v), 4) for k, v in zip(X.columns, full.coef_)} | {'intercept': round(float(full.intercept_), 4)}}
pd.DataFrame({'model': df.model, 'family': fam, 'e_tok_reported': df.e_tok, 'e_tok_loglin': np.exp(pred_lin), 'e_tok_gbm': np.exp(pred_gbm)}).to_csv(f'{OUT}/d3_heldout_predictions.csv', index=False)
# ---------------- D4 ----------------
recs = []
for f in glob.glob(f'{DATA}/Energy-Languages/*/*.csv'):
    lang = os.path.basename(os.path.dirname(f))
    for line in open(f, errors='ignore'):
        import re
        parts = [p.strip() for p in re.split(r'[;,]', line)]
        if len(parts) < 6: continue
        try: pkg, core, gpu, dram, t_ms = map(float, parts[1:6])
        except ValueError: continue
        if t_ms > 0 and pkg > 0: recs.append(dict(lang=lang, bench=parts[0], E=pkg + dram, t_s=t_ms / 1000))
e4 = pd.DataFrame(recs); n_raw4 = len(e4)
e4 = e4[(e4.E / e4.t_s >= 1) & (e4.E / e4.t_s <= 200)].reset_index(drop=True)   # drop RAPL counter-overflow rows (negative or implausible power)
e4.to_csv(f'{OUT}/d4_runs.csv', index=False)
# model: E = P_eff * t (CPU-time-to-energy with one effective power), fit leave-one-language-out
pred = np.zeros(len(e4))
for L in e4.lang.unique():
    tr, te = e4.lang != L, e4.lang == L
    P_eff = np.sum(e4.E[tr] * e4.t_s[tr]) / np.sum(e4.t_s[tr] ** 2)
    pred[te] = P_eff * e4.t_s[te]
P_all = float(np.sum(e4.E * e4.t_s) / np.sum(e4.t_s ** 2))
res |= {'D4_n_runs_raw': n_raw4, 'D4_n_runs': len(e4), 'D4_n_languages': int(e4.lang.nunique()), 'D4_P_eff_W_full_fit': round(P_all, 2),
        'D4_time_to_energy_leave_language_out': metrics(e4.E, pred)}
json.dump(res, open(f'{OUT}/calibration_report.json', 'w'), indent=1); print(json.dumps(res, indent=1))
