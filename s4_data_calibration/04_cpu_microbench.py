"""S4 step 4: CPU micro-benchmark (mechanism check, NOT LLM-scale evidence).
A small GPT-style decoder (nanoGPT-like architecture, random weights) measures CPU time per token
for prefill vs decode with a KV-cache, across prompt length, batch size and FP32 vs INT8 dynamic quantisation.
Labels: time = 'measured' (CPU-seconds in the workspace); any energy derived later = 'modelled'."""
import torch, torch.nn as nn, time, json, sys, resource, numpy as np
torch.manual_seed(0); torch.set_num_threads(4)
OUT = sys.argv[1]
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.ln1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.proj = nn.Linear(d, d)
        s.ln2 = nn.LayerNorm(d); s.fc = nn.Linear(d, 4 * d); s.fc2 = nn.Linear(4 * d, d)
    def forward(s, x, cache=None):
        B, T, D = x.shape; q, k, v = s.qkv(s.ln1(x)).split(D, dim=2)
        q, k, v = [t.view(B, T, s.h, D // s.h).transpose(1, 2) for t in (q, k, v)]
        if cache is not None: k = torch.cat([cache[0], k], 2); v = torch.cat([cache[1], v], 2)
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + s.proj(y.transpose(1, 2).reshape(B, T, D)); x = x + s.fc2(nn.functional.gelu(s.fc(s.ln2(x))))
        return x, (k, v)
class GPT(nn.Module):
    def __init__(s, V=8192, d=512, L=8, h=8, ctx=2048):
        super().__init__(); s.tok = nn.Embedding(V, d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)]); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, V, bias=False)
    def forward(s, idx, caches=None, start=0):
        x = s.tok(idx) + s.pos(torch.arange(start, start + idx.shape[1])); new = []
        for i, b in enumerate(s.blocks):
            x, c = b(x, None if caches is None else caches[i]); new.append(c)
        return s.head(s.ln(x[:, -1:])), new
def run(model, B, n_in, n_out, reps=3):
    pre, dec = [], []
    with torch.inference_mode():
        for _ in range(reps):
            idx = torch.randint(0, 8192, (B, n_in))
            t0 = time.process_time(); logits, caches = model(idx); t1 = time.process_time()
            tok = logits.argmax(-1)
            for j in range(n_out):
                logits, caches = model(tok, caches, start=n_in + j); tok = logits.argmax(-1)
            t2 = time.process_time(); pre.append(t1 - t0); dec.append(t2 - t1)
    p, d = np.median(pre), np.median(dec)
    return dict(B=B, n_in=n_in, n_out=n_out, prefill_cpu_s=p, decode_cpu_s=d,
                prefill_cpu_s_per_token=p / (B * n_in), decode_cpu_s_per_token=d / (B * n_out))
fp32 = GPT().eval(); params_M = sum(p.numel() for p in fp32.parameters()) / 1e6
int8 = torch.ao.quantization.quantize_dynamic(GPT().eval(), {nn.Linear}, dtype=torch.qint8)
res = []; t0 = time.time()
for prec, m in (('FP32', fp32), ('INT8-dynamic', int8)):
    run(m, 1, 64, 4, reps=1)  # warm-up
    for n_in in (128, 512, 1024): res.append(dict(prec=prec, sweep='prompt', **run(m, 1, n_in, 32)))
    for B in (1, 4, 8, 16): res.append(dict(prec=prec, sweep='batch', **run(m, B, 256, 32)))
    print(prec, f'{time.time()-t0:.0f}s', flush=True)
r = {'model_params_M': round(params_M, 1), 'threads': torch.get_num_threads(), 'runs': res,
     'wall_s': round(time.time() - t0, 1), 'peak_rss_GB': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}
fp = [x for x in res if x['prec'] == 'FP32' and x['sweep'] == 'prompt']
r['ratio_prefill_to_decode_per_token_FP32_B1'] = {x['n_in']: round(x['prefill_cpu_s_per_token'] / x['decode_cpu_s_per_token'], 4) for x in fp}
bb = {x['prec']: {} for x in res}
for x in res:
    if x['sweep'] == 'batch': bb[x['prec']][x['B']] = round(x['decode_cpu_s_per_token'] * 1e3, 3)
r['decode_ms_per_token_by_batch'] = bb
r['int8_speedup_decode_B1'] = round([x for x in res if x['prec'] == 'FP32' and x['sweep'] == 'batch' and x['B'] == 1][0]['decode_cpu_s_per_token'] /
                                     [x for x in res if x['prec'] == 'INT8-dynamic' and x['sweep'] == 'batch' and x['B'] == 1][0]['decode_cpu_s_per_token'], 3)
json.dump(r, open(f'{OUT}/cpu_microbench.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in r.items() if k != 'runs'}, indent=1))
