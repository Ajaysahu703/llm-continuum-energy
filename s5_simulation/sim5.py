"""S5 simulator: minute-stepped, trace-driven fluid model of the edge-fog-cloud continuum.
Energy = modelled (calibrated on D3), carbon = modelled (OWID means x labelled diurnal scenario), latency = simulated.
Per-hour component accumulators allow Monte Carlo re-scaling of power parameters after the run (first order, choices fixed)."""
import numpy as np, time
from config import *
J_KWH = 3.6e6
TIERS3 = ['edge', 'fog', 'cloud']
class Sim5:
    def __init__(self, base_opts, scenario='S-MIX', pool='autoscaled', knobs=('tier', 'model', 'prec', 'cap', 'defer'),
                 feats=('carbon', 'load', 'length', 'prompt'), seed=0, Q_min=Q_MIN, load_factor=1.0, A_diurnal=None,
                 kappa=KAPPA_TRUNC, med_nout=41.0, med_nin=928.0, dmax=D_MAX_H, cloud_ndev=None, w_carbon=1.0, ext=None):
        self.rng = np.random.default_rng(seed); self.pool = pool; self.knobs = set(knobs); self.feats = set(feats)
        self.Q_min, self.lf, self.kappa = Q_min, load_factor, kappa; self.med_nout, self.med_nin = med_nout, med_nin
        self.A = GRID['A_diurnal'] if A_diurnal is None else A_diurnal; self.dmax = dmax; self.wC = w_carbon; self.ext = ext
        opts = []
        for o in base_opts:
            for cap in ((0, 1) if 'cap' in self.knobs else (0,)): opts.append(dict(o, cap=cap))
        ref = dict(tier='cloud', model='L', prec='FP16', cap=0)
        keep = lambda o: all(o[a] == ref[a] for a, k in (('tier', 'tier'), ('model', 'model'), ('prec', 'prec'), ('cap', 'cap')) if k not in self.knobs)
        self.all_opts = opts; self.o = [o for o in opts if keep(o)] or [o for o in opts if all(o[a] == ref[a] for a in ref)]
        A_ = lambda k: np.array([o[k] for o in self.o], float)
        self.e_p, self.e_d, self.tpot, self.t_p, self.Qb, self.b = A_('e_p'), A_('e_d'), A_('tpot'), A_('t_p'), A_('Q'), A_('b')
        self.dsp, self.servers, self.cap = A_('dev_s_per_tok'), A_('servers'), A_('cap').astype(bool)
        self.tidx = np.array([TIERS3.index(o['tier']) for o in self.o]); self.K = len(self.o)
        self.PUE = np.array([TIERS[TIERS3[t]]['PUE'] for t in self.tidx]); self.rtt = np.array([TIERS[TIERS3[t]]['rtt_s'] for t in self.tidx])
        self.n_dev = np.array([TIERS[t]['n_dev'] for t in TIERS3], float)
        if cloud_ndev is not None:      # capacity-constrained cloud pool (scenario): scale cloud servers with the pool size
            f_ = cloud_ndev / self.n_dev[2]; self.n_dev[2] = cloud_ndev; self.servers = np.where(self.tidx == 2, self.servers * f_, self.servers)
        self.Pidle = np.array([TIERS[t]['P_max'] * TIERS[t]['P_idle_frac'] * TIERS[t]['PUE'] for t in TIERS3])
        self.emb = np.array([EMBODIED_gCO2e_per_device_hour[t] for t in TIERS3])
        self.Ibar_t = np.array([GRID[SCENARIOS[scenario][t]] for t in TIERS3])
        self.fallback = self._find('cloud', 'L', 'FP16', 0)
    def _find(self, t, m, q, c):
        for i, o in enumerate(self.o):
            if (o['tier'], o['model'], o['prec'], o['cap']) == (t, m, q, c): return i
        return 0
    def I_t(self, hour): return self.Ibar_t * (1 + self.A * np.sin(2 * np.pi * (hour - 12) / 24))      # per tier
    def est(self, n_in, n_dec, rho, hour, I_override=None):
        nI, nO = n_in[:, None], n_dec
        ES = np.maximum((self.tpot * nO).mean(0), 1e-3)
        r = np.minimum(rho[self.tidx], 0.999); c = self.servers
        Wq = (1 + 1.5) / 2 * r ** (np.sqrt(2 * (c + 1)) - 1) / (c * (1 - r)) * ES
        ttft = Wq + self.t_p * nI + self.rtt
        E = self.PUE * (self.e_p * nI + self.e_d * nO)
        I = (self.I_t(hour) if I_override is None else I_override)[self.tidx]
        return E, E / J_KWH * I, ttft
    def run(self, minutes, policy):
        H = lambda *s: np.zeros((24,) + s)
        acc = dict(n=H(), Ed=H(3), Ei=H(3), Cd=H(3), Ci=H(3), Ce=H(3), slo=H(), Q=H(), defer_n=H(), defer_saved_g=H(), tier_n=H(3), tok=H())
        dmap = np.zeros((5, 3, 3)); pmap = np.zeros((5, 3, 3)); Ebin = np.zeros(5); nbin = np.zeros(5); lat = {'ttft': [], 'tpot': []}
        lamQ, lamL, rho = 0.0, 0.0, np.zeros(3); Eref = Cref = None; dec_s = 0.0
        if policy == 'B2_LinUCB':
            dctx = 5; Ainv = np.stack([np.eye(dctx)] * self.K); bvec = np.zeros((self.K, dctx)); alpha = 0.5
        for hour, d in minutes:
            n_in, n_out, q50, q90, q95, tol = d['n_in'], d['n_out'], d['q50'], d['q90'], d['q95'], d['tol']
            if self.lf != 1.0:
                reps = int(np.floor(self.lf)); frac = self.lf - reps
                idx = np.concatenate([np.tile(np.arange(len(n_in)), reps), np.flatnonzero(self.rng.random(len(n_in)) < frac)])
                n_in, n_out, q50, q90, q95, tol = n_in[idx], n_out[idx], q50[idx], q90[idx], q95[idx], tol[idx]
            n = len(n_in)
            if n == 0: continue
            h = int(hour) % 24; t0 = time.perf_counter()
            tau = np.maximum(64.0, q95)
            # decision-time inputs (ablations replace a context feature by a constant)
            nin_d = n_in if 'prompt' in self.feats else np.full(n, self.med_nin)
            q50_d = q50 if 'length' in self.feats else np.full(n, self.med_nout)
            q90_d = q90 if 'length' in self.feats else np.full(n, self.med_nout * 4)
            rho_d = rho if 'load' in self.feats else np.zeros(3)
            I_ov = None if 'carbon' in self.feats else self.Ibar_t
            dec_e = np.where(self.cap, np.minimum(q50_d[:, None], tau[:, None]), q50_d[:, None])
            dec_l = np.where(self.cap, np.minimum(q90_d[:, None], tau[:, None]), q90_d[:, None])
            E, C, _ = self.est(nin_d, dec_e, rho_d, hour, I_ov)
            _, _, ttft = self.est(nin_d, dec_l, rho_d, hour, I_ov)
            Qe = self.Qb - self.kappa * self.cap * (1 - CAP_QUANTILE)
            feas = (ttft <= SLO['ttft_s']) & (self.tpot <= SLO['tpot_s']) & (rho_d[self.tidx] < 0.95)
            if Eref is None: Eref, Cref = max(E.mean(), 1e-9), max(C.mean(), 1e-9)
            J = E / Eref + self.wC * C / Cref
            fb = np.full(n, self.fallback); anyf = feas.any(1)
            if policy in ('B0_cloud_L', 'B1_fixed_deferral'): ch = fb.copy()
            elif policy == 'B0_edge_S': ch = np.full(n, self._find('edge', 'S', 'INT4', 0))
            elif policy == 'B0_latency_greedy': ch = np.argmin(ttft + self.tpot * dec_l, 1)
            elif policy == 'B1_len_threshold': ch = np.where(n_in < 512, self._find('fog', 'S', 'INT8', 0), self.fallback)
            elif policy in ('B1_energy_greedy', 'B1_carbon_greedy', 'B1_energy_greedy_Qfloor'):
                base = C if policy == 'B1_carbon_greedy' else E
                ok = feas & ((Qe >= self.Q_min)[None, :] if policy == 'B1_energy_greedy_Qfloor' else True)
                ch = np.where(ok.any(1), np.argmin(np.where(ok, base, np.inf), 1), fb)
            elif policy.startswith('P'):
                sc = J - lamQ * Qe + lamL * np.maximum(ttft - SLO['ttft_s'], 0)
                ch = np.where(anyf, np.argmin(np.where(feas, sc, np.inf), 1), fb)
            elif policy == 'Oracle':
                # clairvoyant bound: true output lengths, exact per-minute Lagrangian (bisection on the quality dual)
                tl = np.where(self.cap, np.minimum(n_out[:, None], tau[:, None]), n_out[:, None])
                E, C, ttft = self.est(n_in, tl, rho, hour); Jt = E / Eref + self.wC * C / Cref
                feas = (ttft <= SLO['ttft_s']) & (self.tpot <= SLO['tpot_s']) & (rho[self.tidx] < 0.95); anyf = feas.any(1)
                Qm = self.Qb[None, :] - self.kappa * (self.cap[None, :] & (n_out > tau)[:, None])   # realised quality incl. truncation
                pick = lambda lq: np.where(anyf, np.argmin(np.where(feas, Jt - lq * Qm, np.inf), 1), fb)
                qbar = lambda c_: Qm[np.arange(n), c_].mean()
                lo, hi = 0.0, 1.0
                while qbar(pick(hi)) < self.Q_min and hi < 1e4: hi *= 2
                if qbar(pick(0.0)) >= self.Q_min: hi = 0.0
                for _ in range(30 if hi > 0 else 0):
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if qbar(pick(mid)) >= self.Q_min else (mid, hi)
                ch = pick(hi)
            elif policy == 'EXT':     # externally supplied decision rule (S6 reproductions of published methods)
                ch = self.ext(dict(sim=self, E=E, C=C, ttft=ttft, feas=feas, Qe=Qe, J=J, n_in=nin_d, q50=q50_d, q90=q90_d, rho=rho_d, hour=hour, fb=fb, anyf=anyf))
            elif policy == 'B2_LinUCB':
                X = np.column_stack([np.ones(n), np.log1p(nin_d) / 8, np.log1p(q50_d) / 6, np.full(n, rho_d.mean()), np.full(n, h / 24)])
                theta = np.einsum('kij,kj->ki', Ainv, bvec)
                ucb = X @ theta.T + alpha * np.sqrt(np.einsum('ni,kij,nj->nk', X, Ainv, X))
                ch = np.where(anyf, np.argmax(np.where(feas, ucb, -np.inf), 1), fb)
            dec_s += time.perf_counter() - t0
            # deferral (eq 15) with noisy forecast; realised carbon on the true curve
            run_now = np.ones(n, bool)
            if 'defer' in self.knobs and policy in ('P_defer', 'B1_fixed_deferral', 'Oracle') and tol.any():
                hrs = hour + np.arange(self.dmax + 1)
                It_true = np.array([self.I_t(x % 24) for x in hrs])                  # (D+1, 3)
                It_fc = It_true if policy == 'Oracle' else It_true * (1 + 0.05 * self.rng.standard_normal(It_true.shape))
                tt = self.tidx[ch]
                dstar = np.full(n, min(4, self.dmax)) if policy == 'B1_fixed_deferral' else np.argmin(It_fc[:, tt], axis=0)
                go = tol & (dstar > 0); run_now = ~go
                if go.any():
                    nd = np.where(self.cap[ch[go]], np.minimum(n_out[go], tau[go]), n_out[go])
                    Eg = self.PUE[ch[go]] * (self.e_p[ch[go]] * n_in[go] + self.e_d[ch[go]] * nd)
                    tg = self.tidx[ch[go]]
                    Cg = Eg / J_KWH * It_true[dstar[go], tg]; Cnow = Eg / J_KWH * It_true[0, tg]
                    np.add.at(acc['Ed'][h], tg, Eg); np.add.at(acc['Cd'][h], tg, Cg)
                    acc['defer_n'][h] += go.sum(); acc['defer_saved_g'][h] += (Cnow - Cg).sum()
                    acc['slo'][h] += go.sum()     # deferred work is outside the interactive SLO by definition
            # realised outcomes
            s = run_now; c = ch[s]; nd = np.where(self.cap[c], np.minimum(n_out[s], tau[s]), n_out[s])
            busy = np.bincount(self.tidx[c], weights=nd * self.dsp[c], minlength=3) / 60.0
            rho = busy / self.n_dev
            Er, Cr, ttr = self.est(n_in[s], nd[:, None] * np.ones((1, self.K)), rho, hour)
            r = np.arange(s.sum()); Ec, Cc, tc = Er[r, c], Cr[r, c], ttr[r, c]
            np.add.at(acc['Ed'][h], self.tidx[c], Ec); np.add.at(acc['Cd'][h], self.tidx[c], Cc)
            active = self.n_dev if self.pool == 'static' else np.minimum(self.n_dev, np.maximum(1.0, busy / AUTOSCALE_TARGET_UTIL))
            idleJ = self.Pidle * np.maximum(active - busy, 0) * 60.0
            acc['Ei'][h] += idleJ; acc['Ci'][h] += idleJ / J_KWH * self.I_t(hour); acc['Ce'][h] += self.emb * active / 60.0
            ok = (tc <= SLO['ttft_s']) & (self.tpot[c] <= SLO['tpot_s'])
            Qr = self.Qb[ch] - self.kappa * (self.cap[ch] & (n_out > tau))
            acc['n'][h] += n; acc['slo'][h] += ok.sum(); acc['Q'][h] += Qr.sum(); acc['tok'][h] += n_out.sum()
            acc['tier_n'][h] += np.bincount(self.tidx[ch], minlength=3)
            pl = np.clip(np.digitize(n_in, [256, 512, 1024, 2048]), 0, 4); lb = min(2, int(rho.max() / 0.33))
            np.add.at(Ebin, pl[s], Ec); np.add.at(nbin, pl[s], 1)
            mi = np.array([['S', 'M', 'L'].index(self.o[k]['model']) for k in range(self.K)]); pi = np.array([['FP16', 'INT8', 'INT4'].index(self.o[k]['prec']) for k in range(self.K)])
            np.add.at(dmap, (pl, lb, mi[ch]), 1); np.add.at(pmap, (pl, lb, pi[ch]), 1)
            if self.rng.random() < 0.05:
                k = min(200, len(tc)); sel = self.rng.choice(len(tc), k, replace=False)
                lat['ttft'].extend(tc[sel].tolist()); lat['tpot'].extend(self.tpot[c][sel].tolist())
            if policy.startswith('P'):
                lamQ = max(0.0, lamQ + 25.0 * (self.Q_min + 0.002 - Qr.mean())); lamL = max(0.0, lamL + 0.5 * ((~ok).mean() - 0.01))
            if policy == 'B2_LinUCB':
                rew = -(Er[r, c] / Eref + Cr[r, c] / Cref) + 5.0 * (Qr[s] - self.Q_min) - 2.0 * (~ok)
                Xs = X[s]
                for k in np.unique(c):
                    m = c == k; Xk = Xs[m]
                    if len(Xk) > 50: sub = self.rng.choice(len(Xk), 50, replace=False); Xk, rk = Xk[sub], rew[m][sub]
                    else: rk = rew[m]
                    for x_, r_ in zip(Xk, rk):          # Sherman-Morrison rank-1 updates
                        Ax = Ainv[k] @ x_; Ainv[k] -= np.outer(Ax, Ax) / (1 + x_ @ Ax); bvec[k] += r_ * x_
        acc = {k: v.tolist() for k, v in acc.items()}
        return dict(policy=policy, acc=acc, Ebin=Ebin.tolist(), nbin=nbin.tolist(), dmap=dmap.tolist(), pmap=pmap.tolist(), lat={k: v[:20000] for k, v in lat.items()},
                    decision_us_per_req=dec_s / max(1, sum(map(sum, [acc['n']]))) * 1e6, K=self.K)
