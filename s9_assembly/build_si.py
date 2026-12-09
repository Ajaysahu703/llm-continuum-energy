"""Build the Supplementary Information (markdown -> docx -> PDF via pandoc + LibreOffice)."""
import csv, json, re, sys, subprocess, pandas as pd
sys.path.insert(0,'/mnt/project-files/s8/code'); sys.path.insert(0,'/mnt/project-files/s5/code')
from refdb import R
from energy_model import EnergyModel
import config as C
P='/mnt/project-files'; num=json.load(open(f'{P}/s8/ref_numbers.json'))
def cite(s): return re.sub(r'\{((?:S1|X)-[^}]*)\}', lambda m:'['+','.join(str(num[k]) for k in m.group(1).split(',') if k in num)+']', s)
def esc(x): return str(x).replace('|','/').replace('\n',' ').strip()
out=[]; A=out.append
A('# Supplementary Information\n')
A('**Context-aware software-level decision optimisation for energy-efficient and carbon-aware large language model inference across the edge, fog and cloud continuum**\n')
A('Ajay Sahu^1,\\*^ and Niraj Upadhayaya^1^\n\n^1^Department of Computer Science and Engineering, School of Engineering and Sciences, SRM University-AP, Amaravati 522240, Andhra Pradesh, India. \\*Corresponding author: Ajay Sahu (e-mail: ajay.Sa@srmap.edu.in)\n')
A('Contents: Supplementary Fig. S1; Supplementary Tables S1–S7. Reference numbers refer to the main-text reference list. All energy and carbon values are modelled or simulated unless labelled otherwise.\n')
# Fig S1
A('## Supplementary Fig. S1\n\n![](/mnt/project-files/s9/si/FigS1_protocol.png){width=16.5cm}\n')
A('**Supplementary Figure S1. Evaluation protocol.** Data sources (D1–D5), the time-based split, calibration of the energy model against data measured by their sources, trace-driven simulation of all policies, and the statistical analysis. The simulator is purpose-built (vectorised, minute resolution); EdgeSimPy and iFogSim were considered but not used, so no simulator configuration file applies.\n')
# Table S1
log={r['Cand #']:r for r in csv.DictReader(open(f'{P}/s1/S1_Reference_Verification_Log.csv'))}
def title_of(ref):
    head=ref.split(' *')[0]
    if ' et al. ' in head: t=head.split(' et al. ',1)[1]
    else:
        m=re.match(r'^(.*?[A-ZÀ-Ž]\.) (?=[A-Za-z0-9][^.]{3})',head); t=head[m.end():] if m else head
    return t.rstrip('.').split(' In ')[0] if ' In *' in ref else t.rstrip('.')
keys=[k for k in sorted(num,key=num.get) if k.startswith('S1-') and log[k]['Method / technique'].strip()]
keys=[k for k in keys if 'survey' not in log[k]['Type'] and 'comment' not in log[k]['Type'].lower()][:38]
A('## Supplementary Table S1. Verified papers from the main reference list.\n')
A('| S.No. | Title | Methods/Techniques used | Idea used | Limitations | Research gaps | Citation |\n|---|---|---|---|---|---|---|')
for i,k in enumerate(keys,1):
    r=log[k]; A(f"| {i} | {esc(title_of(R[k][0]))} | {esc(r['Method / technique'])} | {esc(r['Key finding'])} | {esc(r['Limitation'])} | {esc(r['Gap supported'])} | [{num[k]}] |")
A('\nIdea used: the finding of the paper that this study builds on or tests. Research gaps: G1, joint multi-knob decisions; G2, realistic trace-driven evaluation; G3, measurement and reporting.\n')
# Table S2, S4 from removed main tables
t12=open(f'{P}/s9/si_tables_1_2.md').read()
a=t12.index('**Table 2.')
A('## '+cite(t12[:a]).replace('**Table 1. Related work compared.**','Supplementary Table S2. Related work compared.').strip()+'\n')
# Table S3 methods
A('## Supplementary Table S3. Comparable methods identified (2021–2026) and how each is used here.\n')
A('| # | Method (first author) | Year | Venue (index) | Decision knobs | Energy or carbon objective | Tiers | Headline result (reported by its authors) | Status here |\n|---|---|---|---|---|---|---|---|---|')
for r in csv.DictReader(open(f'{P}/s6/results/table_S2_methods.csv')):
    A(f"| {r['#']} | {esc(r['Method (first author)'])} | {r['Year']} | {esc(r['Venue (index)'])} | {esc(r['Decision knobs'])} | {esc(r['Energy or carbon objective'])} | {esc(r['Tiers'])} | {esc(r['Headline result (reported)'])} | {esc(r['Status here'])} |")
A('\nReported results were obtained on other workloads and metrics and are not compared numerically with ours.\n')
A('## '+t12[a:].replace('**Table 2. Datasets, sources and splits.**','Supplementary Table S4. Datasets, sources, splits and provenance.').strip())
prov=list(csv.DictReader(open(f'{P}/s4/logs/Data_Provenance_Log.csv')))
A(f'\nThe Data Provenance Log (Data_Provenance_Log.csv, supplied with the code package) lists all {len(prov)} files used, with source URL, version or commit, licence, size, SHA-256 hash and access date.\n')
# Table S5 ablations
L=open(f'{P}/s7/manuscript_S7_long_draft.md').read().splitlines()
abl=[l for l in L if l.startswith('| No ') or l.startswith('| Model choice only') or l.startswith('| Precision choice only')]
A('## Supplementary Table S5. Ablations of P+defer (Azure 2024 test days, S-MIX, n = 12; simulated).\n')
A('| Variant | Energy (Wh req⁻¹) | Wh per 1,000 tokens | SCI (gCO₂e req⁻¹) | SLO (%) | Quality | Energy saving vs best baseline (%) | SCI saving vs best baseline (%) | Change in SCI vs full policy, Holm P |\n|---|---|---|---|---|---|---|---|---|')
for l in abl: A(l)
A('\nExact two-tailed paired Wilcoxon signed-rank tests against the full policy, Holm-corrected; 0.006 is the smallest attainable adjusted value here.\n')
# Table S6 parameters
A('## Supplementary Table S6. Power-model parameters, option table and sources.\n')
A('| Tier | Device | P_max (W) | Idle fraction | Memory bandwidth (GB s⁻¹) | Memory (GB) | PUE | RTT (s) | Devices | Embodied (gCO₂e per device-hour) | Source and provenance |\n|---|---|---|---|---|---|---|---|---|---|---|')
dev={'edge':'Jetson AGX Orin 64 GB','fog':'NVIDIA L4 + host','cloud':'NVIDIA H100 SXM'}; emb={'edge':2,'fog':12,'cloud':60}
for k,T in C.TIERS.items():
    A(f"| {k} | {dev[k]} | {T['P_max']:g} | {T['P_idle_frac']:g} | {T['bw_GBps']:g} | {T['mem_GB']} | {T['PUE']} | {T['rtt_s']} | {T['n_dev']} | {emb[k]} (assumed placeholder) | {esc(T['src'])} |")
em=EnergyModel(f'{P}/s4/results/calibration_report.json')
A(f'\nRoofline calibration factor η = {em.eta:.3f} (geometric mean of cloud ratios to the ML.ENERGY log-linear fit; modelled); achieved bandwidth 60% of peak (assumed); γ = {C.GAMMA_BATCH["value"]} (IQR {C.GAMMA_BATCH["iqr"][0]}–{C.GAMMA_BATCH["iqr"][1]}; modelled from ML.ENERGY inter-token latency); r_p = {C.R_PREFILL["value"]} (CPU micro-benchmark 0.029–0.058, measured CPU time; swept 0.01–0.20); κ = {C.KAPPA_TRUNC}; cap quantile {C.CAP_QUANTILE}; autoscaling target utilisation {C.AUTOSCALE_TARGET_UTIL}; SLOs TTFT {C.SLO["ttft_s"]} s, TPOT {C.SLO["tpot_s"]} s; Q_min {C.Q_MIN}; delay-tolerant share {C.DELAY_TOLERANT_SHARE} (scenario); D_max {C.D_MAX_H} h; grid intensities IN {C.GRID["IN"]}, FR {C.GRID["FR"]}, DE {C.GRID["DE"]} gCO₂e kWh⁻¹ (reported, Our World in Data 2025), diurnal amplitude {C.GRID["A_diurnal"]} (scenario). Quality proxies (MMLU-Redux, reported in the Qwen2.5 technical report): 7B {C.MODELS["S"]["Q"]}, 32B {C.MODELS["M"]["Q"]}, 72B {C.MODELS["L"]["Q"]}; precision losses INT8 0.005, INT4 0.020 (assumed).\n')
A('| Tier | Model | Precision | Batch b | Devices per replica | e_d (J per output token) | e_p (J per input token) | TPOT (s) | Quality proxy |\n|---|---|---|---|---|---|---|---|---|')
for o in em.table():
    A(f"| {o['tier']} | {dict(S='7B',M='32B',L='72B')[o['model']]} | {o['prec']} | {o['b']} | {o['ngpu']} | {o['e_d']:.3f} | {o['e_p']:.4f} | {o['tpot']:.4f} | {o['Q']:.3f} |")
A('\nAll option values are modelled. Each option is offered with and without the output cap, giving K = 20.\n')
# Table S7 per-scenario, predictor calibration, hyper-parameters
d=pd.read_csv(f'{P}/s5/results/scenario_summary.csv',header=[0,1],index_col=[0,1,2])
A('## Supplementary Table S7. Per-scenario results, seed variance, predictor calibration, CPU micro-benchmark and hyper-parameters.\n')
A('**(a) Per-scenario results** (Azure 2024 test days, 4 trace-days × 2 seeds, n = 8; mean ± s.d. across units; simulated).\n')
A('| Scenario | Pools | Policy | Energy (Wh req⁻¹) | SCI (gCO₂e req⁻¹) | Operational carbon (g req⁻¹) | SLO | Quality |\n|---|---|---|---|---|---|---|---|')
nm={'B0_cloud_L':'Always cloud-72B','B1_energy_greedy_Qfloor':'Energy-greedy with floor','P_defer':'P+defer'}
for (sc,pool,pol),r in d.iterrows():
    A(f"| {sc} | {pool} | {nm.get(pol,pol)} | {r[('Wh_req','mean')]:.4f} ± {r[('Wh_req','std')]:.4f} | {r[('sci','mean')]:.4f} ± {r[('sci','std')]:.4f} | {r[('gop_req','mean')]:.4f} ± {r[('gop_req','std')]:.4f} | {r[('slo','mean')]:.3f} | {r[('Q','mean')]:.3f} |")
A('\nThe standard deviations mainly reflect differences between trace-days (conversation versus code); seed-to-seed variation within a day was below 1% of the mean for every policy shown.\n')
pc=json.load(open(f'{P}/s5/results/predictor_calibration.json'))
A('**(b) Output-length predictor calibration** (LightGBM quantile regression with conformal recalibration on day 5; test coverage of each predicted quantile; seed 1).\n')
A('| Trace and day | n requests | Coverage q̂₀.₅ | Coverage q̂₀.₉ | Coverage q̂₀.₉₅ | MAE of q̂₀.₅ (tokens) |\n|---|---|---|---|---|---|')
for k,v in pc.items():
    if not k.endswith('seed1'): continue
    c=v['test_coverage']; A(f"| {k.replace('|seed1','').replace('|',', ')} | {v.get('n','')} | {c['q50']:.3f} | {c['q90']:.3f} | {c['q95']:.3f} | {v.get('MAE_q50',float('nan')):.1f} |")
cb=json.load(open(f'{P}/s4/results/cpu_microbench.json'))
A(f"\n**(c) CPU micro-benchmark** (measured CPU time; {cb['model_params_M']}-million-parameter decoder, {cb['threads']} threads).\n")
A('| Precision | Sweep | Batch | n_in | n_out | Prefill CPU s per token | Decode CPU s per token | Ratio r_p |\n|---|---|---|---|---|---|---|---|')
for r in cb['runs']:
    A(f"| {r['prec']} | {r['sweep']} | {r['B']} | {r['n_in']} | {r['n_out']} | {r['prefill_cpu_s_per_token']:.5f} | {r['decode_cpu_s_per_token']:.5f} | {r['prefill_cpu_s_per_token']/r['decode_cpu_s_per_token']:.3f} |")
A('\n**(d) Hyper-parameters** (from the released code). LightGBM quantile regression: quantiles 0.5, 0.9 and 0.95; 200 trees, learning rate 0.05, 31 leaves; features log prompt length, hour of day and lagged mean output length; training sample of 400,000 requests per run (seeded). Dual ascent per one-minute interval: η_Q = 25 with slack ε_Q = 0.002; η_L = 0.5 with target violation rate ε_L = 0.01. Carbon-forecast noise 5% (Gaussian). LinUCB: exploration α = 0.5, identity prior, 5 context features. Monte Carlo: 10,000 draws, ±20% uniform margins, Gaussian copula with correlation 0.5 across 11 parameter groups. Bootstrap: 2,000 hourly-block resamples. Reproductions (tuned on day 6): PEARL-style budgets 185 J (conversation) and 139 J (code); Hybrid-LLM thresholds 9.77 and 9.28; NSGA-II thresholds t₁ = 8.05, t₂ = 15.2, θ = 0.46 (conversation); actor-critic penalty λ = 5. Seeds 1–5. The Page–Hinkley drift monitor (equation (25)) was verified on synthetic series (S3 checks) and was not run inside the simulations.\n')
open(f'{P}/s9/si/Supplementary_Information.md','w').write('\n'.join(out))
print('written', len(keys),'papers in S1')
