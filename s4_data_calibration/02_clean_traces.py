"""S4 step 2: clean D1 (Azure 2023/2024) and D2 (BurstGPT); report counts; build temporal splits."""
import pandas as pd, numpy as np, sys, json, time, resource
DATA, CLEAN, OUT = sys.argv[1:4]
t0 = time.time(); report = {}
def clean_azure(path, name):
    df = pd.read_csv(path, dtype={'ContextTokens': 'int32', 'GeneratedTokens': 'int32'})
    n0 = len(df)
    df['ts'] = pd.to_datetime(df['TIMESTAMP'], utc=True, format='mixed', errors='coerce'); df = df.drop(columns='TIMESTAMP')
    bad_ts = int(df['ts'].isna().sum()); df = df.dropna(subset=['ts'])
    bad_tok = int(((df.ContextTokens <= 0) | (df.GeneratedTokens <= 0)).sum())
    df = df[(df.ContextTokens > 0) & (df.GeneratedTokens > 0)]
    # outliers: beyond the 99.99th percentile of either token count are flagged (kept, labelled) to avoid silently trimming tails
    hi_in, hi_out = df.ContextTokens.quantile(0.9999), df.GeneratedTokens.quantile(0.9999)
    df['outlier'] = (df.ContextTokens > hi_in) | (df.GeneratedTokens > hi_out)
    df = df.sort_values('ts').reset_index(drop=True)
    df = df.rename(columns={'ContextTokens': 'n_in', 'GeneratedTokens': 'n_out'})
    df['trace'] = name
    report[name] = dict(rows_raw=n0, bad_timestamp=bad_ts, zero_or_negative_tokens=bad_tok, rows_clean=len(df),
                        outliers_flagged=int(df.outlier.sum()), start=str(df.ts.min()), end=str(df.ts.max()),
                        n_in_median=float(df.n_in.median()), n_in_p95=float(df.n_in.quantile(.95)),
                        n_out_median=float(df.n_out.median()), n_out_p95=float(df.n_out.quantile(.95)))
    return df
files = {'azure2023_conv': f'{DATA}/AzurePublicDataset/data/AzureLLMInferenceTrace_conv.csv',
         'azure2023_code': f'{DATA}/AzurePublicDataset/data/AzureLLMInferenceTrace_code.csv',
         'azure2024_conv': f'{DATA}/AzureLLMInferenceTrace_conv_1week.csv',
         'azure2024_code': f'{DATA}/AzureLLMInferenceTrace_code_1week.csv'}
for name, p in files.items():
    df = clean_azure(p, name)
    if name.startswith('azure2024'):
        day = (df.ts.dt.floor('D') - df.ts.dt.floor('D').min()).dt.days
        df['split'] = np.select([day <= 3, day == 4], ['train', 'val'], 'test')   # days 1-4 train, 5 val, 6-7 test
        report[name]['split_counts'] = df.split.value_counts().to_dict()
    else:
        df['split'] = 'crossyear_test'
    df.to_parquet(f'{CLEAN}/{name}.parquet', index=False); del df
    print(name, report[name]['rows_clean'], f'{time.time()-t0:.0f}s', flush=True)
# BurstGPT
b = pd.read_csv(f'{DATA}/BurstGPT_1.csv'); n0 = len(b)
failed = int((b['Response tokens'] == 0).sum())
b = b[b['Response tokens'] > 0].rename(columns={'Request tokens': 'n_in', 'Response tokens': 'n_out', 'Timestamp': 't_s', 'Model': 'model', 'Log Type': 'log_type'})
bad_in = int((b.n_in <= 0).sum()); b = b[b.n_in > 0]
b['outlier'] = (b.n_in > b.n_in.quantile(.9999)) | (b.n_out > b.n_out.quantile(.9999))
b['trace'] = 'burstgpt'; b['split'] = 'crosstrace_test'
b = b.sort_values('t_s').reset_index(drop=True)
report['burstgpt'] = dict(rows_raw=n0, failed_rows_response0=failed, zero_request_tokens=bad_in, rows_clean=len(b),
                          outliers_flagged=int(b.outlier.sum()), span_days=float(b.t_s.max() / 86400),
                          model_mix=b.model.value_counts().to_dict(), log_type=b.log_type.value_counts().to_dict(),
                          n_in_median=float(b.n_in.median()), n_out_median=float(b.n_out.median()))
b.to_parquet(f'{CLEAN}/burstgpt.parquet', index=False)
report['_run'] = dict(wall_s=round(time.time() - t0, 1), peak_rss_GB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
json.dump(report, open(f'{OUT}/trace_cleaning_report.json', 'w'), indent=1, default=str)
print(json.dumps(report, indent=1, default=str))
