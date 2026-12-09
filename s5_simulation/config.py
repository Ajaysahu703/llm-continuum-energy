"""Parameters for the S4 harness. Every value carries a provenance label and source.
'reported' = from a verified source; 'modelled' = fitted/derived here; 'assumed' = provisional scenario value,
to be replaced or swept in S5 (sensitivity)."""
TIERS = {  # device power envelope (reported), memory bandwidth (reported), PUE, RTT
 'edge':  dict(P_max=60.0, P_idle_frac=0.25, bw_GBps=204.8, mem_GB=64, PUE=1.00, rtt_s=0.005, n_dev=40,
               src='Jetson AGX Orin 64GB 15-60 W, 204.8 GB/s (NVIDIA technical brief, reported); P_idle_frac, n_dev, RTT assumed'),
 'fog':   dict(P_max=72.0 + 150.0, P_idle_frac=0.30, bw_GBps=300.0, mem_GB=24, PUE=1.50, rtt_s=0.020, n_dev=8,
               src='NVIDIA L4 72 W, 300 GB/s (NVIDIA page, reported) + 150 W host (assumed); PUE 1.5 small room (assumed)'),
 'cloud': dict(P_max=700.0, P_idle_frac=0.20, bw_GBps=3350.0, mem_GB=80, PUE=1.10, rtt_s=0.080, n_dev=256,
               src='H100 SXM <=700 W, 3.35 TB/s (NVIDIA page, reported); PUE 1.1, pool of 256 GPUs (assumed)'),
}
MODELS = {  # active params (B); quality proxy = MMLU-Redux/100 of Qwen2.5-7B/32B/72B-Instruct (reported: Qwen2.5 Technical Report, Tables 6-8)
 'S': dict(P_act=7.0,  Q=0.754), 'M': dict(P_act=32.0, Q=0.839), 'L': dict(P_act=72.0, Q=0.868)}
PRECISION = {  # bytes per weight (by definition); quality loss Delta_q (assumed); D3 precision dummy
 'FP16': dict(bytes=2.0, dQ=0.000, d3='bf16'), 'INT8': dict(bytes=1.0, dQ=0.005, d3='fp8'), 'INT4': dict(bytes=0.5, dQ=0.020, d3='mxfp4')}
HOSTING = {  # which (model, precision, batch) each tier can host given memory (weights must fit with 20% headroom)
 'edge':  [('S', 'INT4', 1), ('S', 'INT8', 1), ('M', 'INT4', 1)],
 'fog':   [('S', 'FP16', 4), ('S', 'INT8', 8), ('M', 'INT4', 4)],
 'cloud': [('S', 'FP16', 32), ('M', 'FP16', 16), ('L', 'FP16', 8), ('L', 'INT8', 16)],
}
R_PREFILL = dict(value=0.045, range=(0.01, 0.20), src='ratio of prefill to decode time per token; CPU micro-benchmark 0.029-0.058 (measured, S4); swept in S5')
GAMMA_BATCH = dict(value=0.0066, iqr=(0.0040, 0.0106), src='decode slowdown per extra sequence; fitted on D3 ITL vs batch, median of 58 model-GPU-task groups (modelled, S4)')
KAPPA_TRUNC = 0.10      # quality penalty per truncated response at the token cap (assumed; swept)
CAP_QUANTILE = 0.95     # token cap tau_r = max(64, conformal q95 of predicted output length)
AUTOSCALE_TARGET_UTIL = 0.7   # autoscaled pools keep active devices at <= 70% utilisation (scenario)
GRID = {  # yearly mean carbon intensity, gCO2e/kWh, OWID 2025 (reported, D5); diurnal amplitude A (assumed scenario)
 'IN': 670.13, 'FR': 41.44, 'DE': 329.65, 'A_diurnal': 0.15}
SCENARIOS = {'S-IN': dict(edge='IN', fog='IN', cloud='IN'), 'S-MIX': dict(edge='IN', fog='IN', cloud='FR'), 'S-DE': dict(edge='DE', fog='DE', cloud='DE'),
             'S-REV': dict(edge='FR', fog='FR', cloud='IN')}   # carbon-inverted: low-carbon local site, high-carbon remote cloud region (scenario)
EMBODIED_gCO2e_per_device_hour = {'edge': 2.0, 'fog': 12.0, 'cloud': 60.0}   # assumed placeholders; S5 sources LCA values
SLO = {'ttft_s': 1.0, 'tpot_s': 0.10}
Q_MIN = 0.83     # quality floor on the mean proxy (scenario; swept 0.80-0.86)
DELAY_TOLERANT_SHARE = 0.10   # labelled scenario: traces carry no such flag
D_MAX_H = 6
