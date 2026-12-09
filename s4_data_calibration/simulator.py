"""Minute-stepped, trace-driven fluid simulator of the edge-fog-cloud continuum with B0, B1 and the proposed policy.
Energies are 'modelled' (calibrated on D3), carbon 'modelled' with OWID yearly means and an assumed diurnal profile ('scenario')."""
import numpy as np, time
from config import *
J_PER_KWH = 3.6e6
class Sim:
    def __init__(self, opts, scenario, seed=0):
        self.o = opts; self.K = len(opts); self.rng = np.random.default_rng(seed)
        A = lambda k: np.array([o[k] for o in opts], float)
        self.e_p, self.e_d, self.tpot, self.t_p, self.Q, self.cap, self.b = A('e_p'), A('e_d'), A('tpot'), A('t_p'), A('Q'), A('cap_tok_s'), A('b')
        self.dsp, self.servers = A('dev_s_per_tok'), A('servers')
        self.tier = np.array([o['tier'] for o in opts]); self.PUE = np.array([TIERS[t]['PUE'] for t in self.tier])
        self.rtt = np.array([TIERS[t]['rtt_s'] for t in self.tier]); self.Pidle = np.array([TIERS[t]['P_max'] * TIERS[t]['P_idle_frac'] for t in self.tier])
        self.Ibar = np.array([GRID[SCENARIOS[scenario][t]] for t in self.tier])
        self.tiers = ['edge', 'fog', 'cloud']; self.tidx = np.array([self.tiers.index(t) for t in self.tier])
        self.n_dev = np.array([TIERS[t]['n_dev'] for t in self.tiers]); self.Pidle_t = np.array([TIERS[t]['P_max'] * TIERS[t]['P_idle_frac'] * TIERS[t]['PUE'] for t in self.tiers])
    def I(self, hour):            # carbon intensity scenario: yearly mean x diurnal sinusoid (peak at 18:00)
        return self.Ibar * (1 + GRID['A_diurnal'] * np.sin(2 * np.pi * (hour - 12) / 24))
    def estimate(self, n_in, n_hat, rho, hour):
        nI, nO = n_in[:, None], n_hat[:, None]
        ES = (self.tpot * nO).mean(0) if len(n_in) else self.tpot                            # mean service time (s)
        r = np.minimum(rho[self.tidx], 0.999); c = self.servers
        Wq = (1 + 1.5) / 2 * r ** (np.sqrt(2 * (c + 1)) - 1) / (c * (1 - r)) * ES          # M/G/c, Sakasegawa approx., c_s^2 = 1.5 (assumed)
        ttft = Wq + self.t_p * nI + self.rtt
        E = self.PUE * (self.e_p * nI + self.e_d * nO)                                       # J, marginal dynamic energy, eq (2),(4)
        C = E / J_PER_KWH * self.I(hour)                                                       # g, eq (5)
        feas = (ttft <= SLO['ttft_s']) & (self.tpot <= SLO['tpot_s']) & (rho[self.tidx] < 0.95)
        return E, C, ttft, feas
    def run(self, minutes, policy, defer=False, oracle_check=None):
        rho = np.zeros(3); lamQ, lamL = 0.0, 0.0; out = dict(E=0, C=0, n=0, slo_ok=0, Q=0, deferred=0, dec_s=0)
        Eref = Cref = None; pending = {}
        for mi, (hour, d) in enumerate(minutes):
            n_in, n_true, n_hat, tol = d['n_in'], d['n_out'], d['q90'], d['tol']
            t0 = time.perf_counter()
            E, C, ttft, feas = self.estimate(n_in, n_hat, rho, hour)
            if Eref is None: Eref, Cref = E.mean(), C.mean()
            score = None
            if policy in ('B0_cloud_L', 'B1_fixed_deferral'): ch = np.full(len(n_in), self.idx('cloud', 'L', 'FP16'))
            elif policy == 'B0_edge_S': ch = np.full(len(n_in), self.idx('edge', 'S', 'INT4'))
            elif policy == 'B0_latency_greedy': ch = np.argmin(ttft + self.tpot * n_hat[:, None], 1)
            elif policy == 'B1_len_threshold': ch = np.where(n_in < 512, self.idx('fog', 'S', 'INT8'), self.idx('cloud', 'L', 'FP16'))
            elif policy in ('B1_energy_greedy', 'B1_carbon_greedy'):
                base = E if policy == 'B1_energy_greedy' else C
                ch = np.argmin(np.where(feas, base, np.inf), 1); ch = np.where(feas.any(1), ch, self.idx('cloud', 'L', 'FP16'))
            elif policy == 'P':
                score = E / Eref + C / Cref - lamQ * self.Q + lamL * np.maximum(ttft - SLO['ttft_s'], 0)
                ch = np.argmin(np.where(feas, score, np.inf), 1); ch = np.where(feas.any(1), ch, self.idx('cloud', 'L', 'FP16'))
            out['dec_s'] += time.perf_counter() - t0
            # deferral of delay-tolerant requests (forecast = scenario curve; eq (15))
            run_now = np.ones(len(n_in), bool)
            if defer and tol.any():
                hrs = hour + np.arange(0, D_MAX_H + 1)
                It = np.array([self.I(h % 24) for h in hrs])          # (D+1, K)
                if policy == 'B1_fixed_deferral': dstar = np.full(len(n_in), 4)
                else: dstar = np.argmin(It[:, ch], axis=0)
                go = tol & (dstar > 0); run_now = ~go; out['deferred'] += int(go.sum())
                Cdef = E[go, ch[go]] / J_PER_KWH * It[dstar[go], ch[go]]
                out['C'] += Cdef.sum(); out['E'] += E[go, ch[go]].sum()     # energy at estimated length (deferred work not in SLO stats)
            # realised outcomes with true output length and post-assignment utilisation
            sel = run_now; c_sel = ch[sel]
            dev_s = np.bincount(self.tidx[c_sel], weights=n_true[sel] * self.dsp[c_sel], minlength=3) / 60.0
            rho = dev_s / self.n_dev
            idle_J = (self.Pidle_t * self.n_dev * 60.0 * np.clip(1 - rho, 0, 1))           # unused capacity this minute (idle share)
            out['E'] += idle_J.sum(); out['C'] += (idle_J / J_PER_KWH * self.I(hour)[[self.idx('edge','S','INT4'), self.idx('fog','S','INT8'), self.idx('cloud','L','FP16')]]).sum()
            Et, Ct, ttft_t, _ = self.estimate(n_in[sel], n_true[sel].astype(float), rho, hour)
            r = np.arange(sel.sum())
            out['E'] += Et[r, c_sel].sum(); out['C'] += Ct[r, c_sel].sum(); out['n'] += len(n_in)
            ok = (ttft_t[r, c_sel] <= SLO['ttft_s']) & (self.tpot[c_sel] <= SLO['tpot_s'])
            out['slo_ok'] += int(ok.sum()) + int((~sel).sum()); out['Q'] += self.Q[ch].sum()
            if policy == 'P':      # projected dual ascent, eq (14)
                lamQ = max(0.0, lamQ + 2.0 * (Q_MIN - self.Q[ch].mean())); lamL = max(0.0, lamL + 0.5 * ((~ok).mean() - 0.01))
        return dict(policy=policy + ('+defer' if defer else ''), requests=out['n'], energy_kWh=out['E'] / J_PER_KWH, carbon_kg=out['C'] / 1e3,
                    Wh_per_request=out['E'] / J_PER_KWH * 1e3 / out['n'], gCO2e_per_request=out['C'] / out['n'],
                    SLO_attainment=out['slo_ok'] / out['n'], mean_quality=out['Q'] / out['n'], deferred=out['deferred'],
                    decision_us_per_request=out['dec_s'] / out['n'] * 1e6)
    def idx(self, t, m, q): return [i for i, o in enumerate(self.o) if (o['tier'], o['model'], o['prec']) == (t, m, q)][0]
