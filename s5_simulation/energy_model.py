"""Phase-aware per-option energy/latency estimates (equations (1)-(9))."""
import numpy as np, json
from config import *
class EnergyModel:
    def __init__(self, calib_json):
        c = json.load(open(calib_json))['loglinear_coefficients_full_fit']; self.c = c
        # D3-predicted e_tok on H100 for each cloud option (reported-data fit -> modelled)
        self.opts = []
        for tier, lst in HOSTING.items():
            T = TIERS[tier]
            for m, q, b in lst:
                Pa = MODELS[m]['P_act']; byt = PRECISION[q]['bytes']
                ngpu = int(np.ceil(Pa * byt * 1.2 / T['mem_GB']))                 # devices needed to hold weights (+20% headroom)
                tpot_roof = Pa * 1e9 * byt / (ngpu * T['bw_GBps'] * 1e9)      # memory-bound decode step, tensor-parallel (s)
                self.opts.append(dict(tier=tier, model=m, prec=q, b=b, ngpu=ngpu, tpot_roof=tpot_roof))
        # calibrate roofline efficiency eta so that cloud e_tok matches the D3 fit (H100, lm-arena-chat)
        ratios = []
        for o in self.opts:
            if o['tier'] != 'cloud': continue
            ngpu = o['ngpu']
            le = (c['intercept'] + c['lPact'] * np.log(MODELS[o['model']]['P_act']) + c['lPtot'] * np.log(MODELS[o['model']]['P_act'])
                  + c['lb'] * np.log(o['b']) + c['lngpu'] * np.log(ngpu) + c['fp8'] * (PRECISION[o['prec']]['d3'] == 'fp8') + c['mxfp4'] * (PRECISION[o['prec']]['d3'] == 'mxfp4'))
            o['e_tok_d3'] = float(np.exp(le))
            e_roof = TIERS['cloud']['P_max'] * ngpu * o['tpot_roof'] * (1 + GAMMA_BATCH['value'] * (o['b'] - 1)) / o['b']
            ratios.append(o['e_tok_d3'] / e_roof)
        self.eta = float(np.exp(np.mean(np.log(ratios))))                    # geometric-mean calibration factor
        for o in self.opts:
            T = TIERS[o['tier']]; slow = 1 + GAMMA_BATCH['value'] * (o['b'] - 1)
            o['tpot'] = o['tpot_roof'] * slow * self.eta_time()
            o['e_d'] = o.get('e_tok_d3', T['P_max'] * o['ngpu'] * o['tpot_roof'] * slow / o['b'] * self.eta)   # J per output token
            o['e_p'] = R_PREFILL['value'] * o['e_d']                                               # J per input token
            o['t_p'] = R_PREFILL['value'] * o['tpot'] / o['b']
            o['Q'] = MODELS[o['model']]['Q'] - PRECISION[o['prec']]['dQ']
            o['dev_s_per_tok'] = o['ngpu'] * o['tpot'] / o['b']                                    # device-seconds per output token
            o['servers'] = T['n_dev'] / o['ngpu'] * o['b']                                          # concurrent sequences (M/G/c)
            o['cap_tok_s'] = T['n_dev'] / o['dev_s_per_tok']
    def eta_time(self): return 1.0 / 0.6     # achieved bandwidth ~60% of peak (assumed; S5 fits on D3 ITL)
    def table(self): return self.opts
