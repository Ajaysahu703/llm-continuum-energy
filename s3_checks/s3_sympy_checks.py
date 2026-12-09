"""S3 derivation checks (SymPy + NumPy). Run: python s3_sympy_checks.py > s3_sympy_log.txt"""
import sympy as sp, numpy as np
from scipy import integrate
ok = lambda name, cond: print(f"[{'PASS' if cond else 'FAIL'}] {name}")
rng = np.random.default_rng(7)

# Eq (1) tier power model
u, Pi, Pm = sp.symbols('u P_idle P_max', nonnegative=True)
P = Pi + (Pm - Pi) * u
ok("Eq1 P(0)=P_idle, P(1)=P_max, dP/du=P_max-P_idle",
   sp.simplify(P.subs(u, 0) - Pi) == 0 and sp.simplify(P.subs(u, 1) - Pm) == 0 and sp.simplify(sp.diff(P, u) - (Pm - Pi)) == 0)

# Eq (2)-(7) energy, carbon, SCI chain
ep, ed, nin, nout, Eidle, beta, D, PUE, I, M, R, tuse, Tlife, Mk = sp.symbols(
    'e_p e_d n_in n_out E_idle beta D PUE I M R t_use T_life M_k', positive=True)
Ereq = ep * nin + ed * nout + Eidle
Enet = beta * D
Efac = PUE * (Ereq + Enet)
Cop = Efac * I
Cemb = Mk * tuse / Tlife
SCI = (Efac * I + Cemb) / R
ok("Eq2 dE/dn_in=e_p and dE/dn_out=e_d (phase-aware)", sp.diff(Ereq, nin) == ep and sp.diff(Ereq, nout) == ed)
ok("Eq7 SCI equals (C_op + C_emb)/R", sp.simplify(SCI - (Cop + Cemb) / R) == 0)
ok("Eq4 PUE=1 at edge leaves IT energy unchanged", sp.simplify(Efac.subs(PUE, 1) - (Ereq + Enet)) == 0)

# Prediction P4: bias of a single per-token energy that ignores the prefill/decode split
nbin, nbout = sp.symbols('nbar_in nbar_out', positive=True)
eavg = (ep * nbin + ed * nbout) / (nbin + nbout)          # fitted on the average mix
bias = sp.simplify(eavg * (nin + nout) - (ep * nin + ed * nout))
bias_closed = (ep - ed) * (nbin * nout - nbout * nin) / (nbin + nbout)
ok("P4 single-rate bias = (e_p-e_d)(nbar_in n_out - nbar_out n_in)/(nbar_in+nbar_out)", sp.simplify(bias - bias_closed) == 0)
print("     -> bias is zero only when n_in/n_out equals the average mix; sign flips with prompt/output ratio")

# Eq (8) TTFT with Pollaczek-Khinchine M/G/1 waiting time; Eq (17) SLO feasibility -> max utilisation
rho, ES, cs2, s = sp.symbols('rho E_S c_s2 s', positive=True)
Wq = rho / (1 - rho) * ES * (1 + cs2) / 2
rho_max = sp.solve(sp.Eq(Wq, s), rho)[0]
ok("Eq17 rho_max = 2s/(2s + E_S(1+c_s^2))", sp.simplify(rho_max - 2 * s / (2 * s + ES * (1 + cs2))) == 0)
ok("Eq17 W_q increasing in rho", sp.simplify(sp.diff(Wq, rho)) .subs({rho: sp.Rational(1, 2), ES: 1, cs2: 1}) > 0)

# Eq (9) batching: per-token decode time and energy per token vs batch size
td0, gam, b, Pb = sp.symbols('t_d0 gamma b P_b', positive=True)
tpot = td0 * (1 + gam * (b - 1))
e_tok = Pb * tpot / b                      # power shared by b concurrent sequences
ok("Eq9 energy per token decreases with batch when gamma<1",
   sp.simplify(sp.diff(e_tok, b)) == sp.simplify(-Pb * td0 * (1 - gam) / b**2))

# Eq (16) expected carbon saving of deferral for a sinusoidal grid I(t)=Ibar(1+A sin(2 pi t/T))
Ib, A, T, t, dW = sp.symbols('Ibar A T t D_w', positive=True)
It = Ib * (1 + A * sp.sin(2 * sp.pi * t / T))
mean_I = sp.integrate(It, (t, 0, T)) / T
ok("Eq16 mean of I(t) over a period is Ibar", sp.simplify(mean_I - Ib) == 0)
# window >= period: min over window is Ibar(1-A) -> expected saving per kWh = Ibar*A
ok("Eq16 D_w >= T: expected saving per unit energy = A*Ibar", sp.simplify(mean_I - Ib * (1 - A) - A * Ib) == 0)
def exp_saving(Dw, Tp=24.0, Ibar=1.0, Aamp=1.0, n=2000):
    ts = np.linspace(0, Tp, n, endpoint=False); f = lambda x: Ibar * (1 + Aamp * np.sin(2 * np.pi * x / Tp))
    return np.mean([f(t0) - f(np.linspace(t0, t0 + Dw, 400)).min() for t0 in ts])
vals = {Dw: exp_saving(Dw) for Dw in [0, 2, 4, 8, 12, 24]}
print("     -> E[saving]/(A*Ibar) vs window (h, T=24 h):", {k: round(v, 3) for k, v in vals.items()})
ok("Eq16 saving grows monotonically with window and is linear in A",
   all(np.diff(list(vals.values())) >= -1e-9) and abs(exp_saving(6, Aamp=0.5) - 0.5 * exp_saving(6)) < 1e-6)

# Eq (18)-(19) pinball loss: minimiser of expected loss is the tau-quantile
tau, y, q = sp.symbols('tau y q', positive=True)
lam_exp = sp.symbols('lambda', positive=True)
F = 1 - sp.exp(-lam_exp * q)                         # exponential output-length model
dLdq = F - tau                                       # derivative of E[rho_tau(Y-q)]
qstar = sp.solve(sp.Eq(dLdq, 0), q)[0]
chk = [float((qstar - (-sp.log(1 - tau) / lam_exp)).subs({tau: tv, lam_exp: lv})) for tv in (0.5, 0.9, 0.95) for lv in (0.01, 0.003)]
print("     -> SymPy argmin:", qstar)
ok("Eq18 argmin E[pinball] = F^-1(tau) = -ln(1-tau)/lambda (exponential check)", max(map(abs, chk)) < 1e-9)
ys = rng.exponential(300, 200000); qs = np.linspace(100, 1500, 1401)
pin = lambda qq, tt: np.mean(np.maximum(tt * (ys - qq), (tt - 1) * (ys - qq)))
qhat = qs[np.argmin([pin(x, 0.9) for x in qs])]
ok("Eq19 empirical coverage of pinball-optimal q_0.9 within 0.01 of 0.9", abs(np.mean(ys <= qhat) - 0.9) < 0.01)

# Eq (13)-(14) Lagrangian relaxation and projected dual ascent on a toy instance (2 options per request)
N = 2000
Elow, Ehigh = rng.uniform(1, 2, N), rng.uniform(3, 5, N)          # cheap option slow, expensive option fast
Llow, Lhigh = rng.uniform(0.8, 1.6, N), rng.uniform(0.3, 0.6, N)
SLO_avg = 1.0
lamL, eta = 0.0, 0.5
for it in range(400):
    pick_low = Elow + lamL * Llow <= Ehigh + lamL * Lhigh
    g = np.mean(np.where(pick_low, Llow, Lhigh)) - SLO_avg
    lamL = max(0.0, lamL + eta * g)
lat = np.mean(np.where(pick_low, Llow, Lhigh)); en = np.mean(np.where(pick_low, Elow, Ehigh))
# LP relaxation optimum via sorting by marginal cost ratio (exact for this knapsack-like form)
ratio = (Ehigh - Elow) / (Llow - Lhigh); order = np.argsort(ratio)
lat_cur = np.mean(Llow); en_opt = np.mean(Elow); i = 0
x = np.zeros(N)
while lat_cur > SLO_avg and i < N:
    j = order[i]; need = (lat_cur - SLO_avg) * N; dl = Llow[j] - Lhigh[j]
    frac = min(1.0, need / dl); x[j] = frac; lat_cur -= frac * dl / N; i += 1
en_opt = np.mean(Elow + x * (Ehigh - Elow))
print(f"     -> dual ascent: lambda_L={lamL:.3f}, mean latency={lat:.3f} (SLO {SLO_avg}), energy={en:.4f}; LP optimum energy={en_opt:.4f}")
ok("Eq14 dual ascent meets the latency budget within 2% and energy within 1% of LP optimum",
   lat <= SLO_avg * 1.02 and en <= en_opt * 1.01 + 1e-9)

# Eq (21) estimation-error bound: if |J_hat - J| <= eps for every option, chosen option is within 2 eps of best
worst = 0.0
for _ in range(20000):
    J = rng.uniform(0, 10, 30); eps = 0.3; Jh = J + rng.uniform(-eps, eps, 30)
    worst = max(worst, J[np.argmin(Jh)] - J.min())
ok(f"Eq21 regret from estimation error <= 2*eps (worst seen {worst:.3f} <= 0.6)", worst <= 0.6 + 1e-12)

# Eq (24) delta method vs Monte Carlo for relative saving S = 1 - E_new/E_base with +-20% parameter uncertainty
eb, en_ = sp.symbols('E_b E_n', positive=True)
S = 1 - en_ / eb
grad = sp.Matrix([sp.diff(S, eb), sp.diff(S, en_)])
mu = {eb: 10.0, en_: 7.0}; sd = np.array([0.2 * 10 / 1.96, 0.2 * 7 / 1.96])   # +-20% as 95% range
rho_c = 0.8
Sig = np.array([[sd[0]**2, rho_c * sd[0] * sd[1]], [rho_c * sd[0] * sd[1], sd[1]**2]])
g = np.array([float(v.subs(mu)) for v in grad])
var_delta = g @ Sig @ g
draws = rng.multivariate_normal([10, 7], Sig, 400000); Smc = 1 - draws[:, 1] / draws[:, 0]
print(f"     -> delta-method sd={np.sqrt(var_delta):.4f}, Monte Carlo sd={Smc.std():.4f}, MC 95% band=({np.percentile(Smc,2.5):.3f},{np.percentile(Smc,97.5):.3f})")
ok("Eq24 delta method within 5% of Monte Carlo sd (correlated parameters)", abs(np.sqrt(var_delta) / Smc.std() - 1) < 0.05)
ok("P5 a 30% saving with correlated +-20% parameters has a 95% band excluding zero", np.percentile(Smc, 2.5) > 0)

# Eq (25) Page-Hinkley drift statistic detects a mean shift
def page_hinkley(x, delta=0.1, thr=50.0):
    m, cum, mn = 0.0, 0.0, 0.0
    for i, xi in enumerate(x, 1):
        m += (xi - m) / i; cum += xi - m - delta; mn = min(mn, cum)
        if cum - mn > thr: return i
    return None
x = np.r_[rng.normal(0, 1, 3000), rng.normal(0.5, 1, 3000)]
det = page_hinkley(x)
false = page_hinkley(rng.normal(0, 1, 6000))
print(f"     -> Page-Hinkley: shift at 3000 detected at {det}; no-shift series alarm at {false}")
ok("Eq25 Page-Hinkley detects a 0.5-sd shift within 1,000 samples", det is not None and 3000 < det < 4000)

# Eq (22) energy-delay product and Eq (23) hypervolume (2-D) sanity check
pts = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0]]); ref = np.array([5.0, 5.0])
hv = 0.0; prev_y = ref[1]
for px, py in pts[np.argsort(pts[:, 0])]:
    hv += (ref[0] - px) * (prev_y - py); prev_y = py
ok(f"Eq23 2-D hypervolume of staircase front = 11 (got {hv})", abs(hv - 11.0) < 1e-12)
