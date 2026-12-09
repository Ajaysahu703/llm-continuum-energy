"""S5 driver: build the job grid, run jobs in parallel with resumable per-job JSON outputs."""
import sys, os, json, pickle, itertools, hashlib, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
CACHE, RUNS, RES4 = sys.argv[1:4]; NPROC = int(sys.argv[4]); ONLY = sys.argv[5] if len(sys.argv) > 5 else None
os.makedirs(RUNS, exist_ok=True)
MAIN = ['B0_cloud_L', 'B0_edge_S', 'B0_latency_greedy', 'B1_len_threshold', 'B1_energy_greedy', 'B1_energy_greedy_Qfloor',
        'B1_carbon_greedy', 'B1_fixed_deferral', 'B2_LinUCB', 'P', 'P_defer']
DAYS = ['azure2024_conv_day6', 'azure2024_conv_day7', 'azure2024_code_day6', 'azure2024_code_day7']
ALLK, ALLF = ['tier', 'model', 'prec', 'cap', 'defer'], ['carbon', 'load', 'length', 'prompt']
def jobs():
    J = []
    add = lambda grp, day, seed, pol, **kw: J.append(dict(grp=grp, day=day, seed=seed, policy=pol, kw=kw))
    for day, seed, pol in itertools.product(DAYS, range(1, 6), MAIN): add('main', day, seed, pol)
    for scen, pool in (('S-IN', 'autoscaled'), ('S-DE', 'autoscaled'), ('S-MIX', 'static')):
        for day, seed, pol in itertools.product(DAYS, (1, 2), ('B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer')): add('scenario', day, seed, pol, scenario=scen, pool=pool)
    abl = [('no_' + f, dict(feats=[x for x in ALLF if x != f])) for f in ALLF] + [('no_' + k, dict(knobs=[x for x in ALLK if x != k])) for k in ALLK] \
        + [('only_' + k, dict(knobs=[k])) for k in ('tier', 'model', 'prec', 'cap')]
    for (name, kw), day, seed in itertools.product(abl, DAYS, (1, 2, 3)): add('ablation:' + name, day, seed, 'P_defer', **kw)
    for lf, pol in itertools.product((0.5, 1.0, 2.0, 4.0), ('B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer')): add('load', 'azure2024_conv_day6', 1, pol, load_factor=lf)
    for dd, seed, pol in itertools.product((3, 12, 21, 30, 39, 48, 57), (1, 2), ('B0_cloud_L', 'B1_len_threshold', 'B1_energy_greedy_Qfloor', 'P_defer')): add('crosstrace', f'burstgpt_day{dd}', seed, pol)
    for seed, pol in itertools.product(range(1, 6), ('B0_cloud_L', 'B1_len_threshold', 'B1_energy_greedy_Qfloor', 'P_defer')): add('crossyear', 'azure2023_conv', seed, pol)
    for A, dm, pol in itertools.product((0.0, 0.15, 0.3, 0.5), (2, 6, 12), ('P', 'P_defer')): add('grid', 'azure2024_conv_day6', 1, pol, A_diurnal=A, dmax=dm)
    for rp, pol in itertools.product((0.01, 0.045, 0.2), ('B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer')): add('rprefill', 'azure2024_conv_day6', 1, pol, r_prefill=rp)
    for qm, pol in itertools.product((0.80, 0.83, 0.86), ('B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer')): add('qmin', 'azure2024_conv_day6', 1, pol, Q_min=qm)
    for day, seed, pol in itertools.product(('azure2024_conv_day6', 'azure2024_code_day6'), (1, 2, 3), ('B0_cloud_L', 'B1_energy_greedy_Qfloor', 'P_defer')): add('p1bins', day, seed, pol, tag='p1')
    for day, seed in itertools.product(DAYS, range(1, 6)): add('main', day, seed, 'Oracle')
    # continuum scenarios where the tier knob can matter: carbon-inverted grid, and a capacity-constrained cloud pool
    CPOL = ('B0_cloud_L', 'B1_energy_greedy_Qfloor', 'B1_carbon_greedy', 'B2_LinUCB', 'P', 'P_defer')
    for day, seed, pol in itertools.product(DAYS, (1, 2), CPOL): add('cont:S-REV', day, seed, pol, scenario='S-REV')
    for day, seed, pol in itertools.product(DAYS, (1, 2), CPOL): add('cont:cloud8', day, seed, pol, cloud_ndev=8)
    for day, seed in itertools.product(DAYS, (1, 2)):
        add('cont:S-REV', day, seed, 'P_defer', scenario='S-REV', knobs=['model', 'prec', 'cap', 'defer'], tag='no_tier')
        add('cont:cloud8', day, seed, 'P_defer', cloud_ndev=8, knobs=['model', 'prec', 'cap', 'defer'], tag='no_tier')
        for wc in (4.0, 16.0):   # carbon-priority weight on the objective (eq. 11) in the carbon-inverted scenario
            add('cont:S-REV-w', day, seed, 'P_defer', scenario='S-REV', w_carbon=wc)
            add('cont:S-REV-w', day, seed, 'P_defer', scenario='S-REV', w_carbon=wc, knobs=['model', 'prec', 'cap', 'defer'], tag='no_tier')
    for j in J: j['id'] = hashlib.md5(json.dumps(j, sort_keys=True).encode()).hexdigest()[:12]
    return J
def work(j):
    out = f"{RUNS}/{j['id']}.json"
    if os.path.exists(out): return j['id'], 'cached'
    import config; from energy_model import EnergyModel; from sim5 import Sim5
    kw = dict(j['kw']); rp = kw.pop('r_prefill', None); kw.pop('tag', None)
    config.R_PREFILL['value'] = 0.045 if rp is None else rp   # reset every job: pool workers are reused
    import energy_model; energy_model.R_PREFILL = config.R_PREFILL
    opts = EnergyModel(f'{RES4}/calibration_report.json').table()
    day = j['day']; f = f"{CACHE}/{day}_s{j['seed']}.pkl" if 'azure2023' in day else f"{CACHE}/{day}_s{j['seed']}.pkl"
    mins = pickle.load(open(f, 'rb'))
    med = (8.0, 1930.0) if 'code' in day else ((36.0, 262.0) if 'burst' in day else (41.0, 928.0))
    t0 = time.time(); sim = Sim5(opts, seed=j['seed'], med_nout=med[0], med_nin=med[1], **kw); r = sim.run(mins, j['policy'])
    r.update(job=j, wall_s=round(time.time() - t0, 1)); json.dump(r, open(out, 'w')); return j['id'], r['wall_s']
if __name__ == '__main__':
    J = jobs()
    if ONLY: J = [j for j in J if j['grp'].startswith(ONLY)]
    J = [j for j in J if os.path.exists(f"{CACHE}/{j['day']}_s{j['seed']}.pkl")]
    print(len(J), 'jobs ready', flush=True); t0 = time.time()
    with Pool(NPROC) as p:
        for i, (jid, w) in enumerate(p.imap_unordered(work, J), 1):
            if i % 10 == 0 or i == len(J): print(i, jid, w, f'{time.time()-t0:.0f}s', flush=True)
