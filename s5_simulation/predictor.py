"""Output-length quantile predictor (equations (18)-(19)): LightGBM with pinball loss, trained on training days only."""
import numpy as np, pandas as pd, lightgbm as lgb
FEATS = ['l_in', 'hour', 'lag_mean_lout']
def features(df):
    f = pd.DataFrame({'l_in': np.log1p(df.n_in.values), 'hour': df.ts.dt.hour.values + df.ts.dt.minute.values / 60})
    minute = df.ts.dt.floor('min')
    m = np.log1p(df.n_out).groupby(minute.values).mean()
    lag = m.shift(1).reindex(minute.values).values           # previous minute's realised mean (no look-ahead)
    f['lag_mean_lout'] = np.where(np.isnan(lag), np.nanmean(m.values), lag)
    return f
class LengthPredictor:
    def __init__(self, quantiles=(0.5, 0.9)): self.q = quantiles; self.m = {}
    def fit(self, df, n=400000, seed=0):
        s = df.sample(min(n, len(df)), random_state=seed).sort_values('ts'); X = features(s); y = np.log1p(s.n_out.values)
        for q in self.q:
            self.m[q] = lgb.LGBMRegressor(objective='quantile', alpha=q, n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1).fit(X[FEATS], y)
        return self
    def predict(self, X): return {q: np.expm1(self.m[q].predict(X[FEATS])) for q in self.q}
