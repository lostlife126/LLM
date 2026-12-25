import json, glob, os, statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..', '..', '..'))
os.chdir(REPO)

EXPS = {
    'moe_ctrl(92+93)': ['results/tessera_progress/92_gemma4_moe/seed_*/*.metrics.json',
                        'results/tessera_progress/93_gemma4_moe_control/seed_*/*.metrics.json'],
    'moe_ppmi(93)': ['results/tessera_progress/93_gemma4_moe_ppmi/seed_*/*.metrics.json'],
    'moe_scale24': ['results/tessera_progress/102_moe_scale24/seed_*/*.metrics.json'],
    'moe_top1': ['results/tessera_progress/102_moe_top1/seed_*/*.metrics.json'],
    'moe_cap': ['results/tessera_progress/102_moe_cap/seed_*/*.metrics.json'],
    'moe_router': ['results/tessera_progress/102_moe_router/seed_*/*.metrics.json'],
    'moe_combo': ['results/tessera_progress/102_moe_combo_scale24_cap/seed_*/*.metrics.json'],
    'wide': ['results/tessera_progress/91_gemma4_wide/seed_*/*.metrics.json'],
    'wide_scale24': ['results/tessera_progress/100_d19_attn_scale24/seed_*/*.metrics.json'],
}


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def mean(x):
    return sum(x) / len(x)


def std(x):
    return st.stdev(x) if len(x) > 1 else 0.0


data = {}
for name, pats in EXPS.items():
    ds = {}
    for pat in pats:
        for p in sorted(glob.glob(pat)):
            seed = int(os.path.basename(os.path.dirname(p)).split('_')[1])
            ds[seed] = load(p)
    if ds:
        data[name] = ds

print('=== experiments found ===')
for name, ds in data.items():
    print(name, sorted(ds))

print('\n=== per-seed val ===')
for name, ds in data.items():
    ss = sorted(ds)
    vals = [ds[s]['loss']['validation_final'] for s in ss]
    params = sorted(set(ds[s]['params']['total'] for s in ss))
    print(f'--- {name}: n={len(ss)} params={params} mean={mean(vals):.5f} sd={std(vals):.5f} ---')
    for s in ss:
        d = ds[s]
        q = d['quality']; dy = d['dynamics']
        print(f"  seed {s} val={d['loss']['validation_final']:.5f} "
              f"acc={q['final_validation_accuracy']:.5f} top5={q['validation_top5_accuracy']:.5f} "
              f"bpb={q['validation_bits_per_byte']:.5f} mrr={q['validation_mrr']:.5f} "
              f"ctx={dy['validation_context_gain']:.5f} sec={d['runtime']['seconds']:.1f} "
              f"gmean={dy['grad_norm_mean']:.3f}")

print('\n=== 2-seed table (seeds 1234,1235) ===')
S2 = [1234, 1235]
for name, ds in data.items():
    if all(s in ds for s in S2):
        v = [ds[s]['loss']['validation_final'] for s in S2]
        print(f'{name:16s} s1234={v[0]:.5f} s1235={v[1]:.5f} mean={mean(v):.5f} sd={std(v):.5f}')

def delta_row(name, ds, ref, label):
    ss = sorted(set(ds) & set(ref))
    if not ss:
        return
    diffs = [ds[s]['loss']['validation_final'] - ref[s]['loss']['validation_final'] for s in ss]
    sd = std(diffs)
    t = mean(diffs) / (sd / len(diffs) ** 0.5) if sd > 0 and len(diffs) > 1 else 0.0
    print(f'{label:28s} n={len(ss)} ' + ' '.join(f'{s}:{x:+.5f}' for s, x in zip(ss, diffs)) +
          f' mean={mean(diffs):+.5f} sd={sd:.5f} t={t:.2f} better={sum(1 for x in diffs if x < 0)}/{len(diffs)}')

print('\n=== per-seed deltas (all common seeds) ===')
for name, ds in data.items():
    if name.startswith('moe_') and name not in ('moe_ctrl(92+93)',):
        delta_row(name, ds, data['moe_ctrl(92+93)'], f'{name} - moe_ctrl')
        delta_row(name, ds, data['wide'], f'{name} - wide')
        delta_row(name, ds, data['wide_scale24'], f'{name} - wide_scale24')

print('\n=== 5-seed means for extended experiments ===')
for name in ('moe_scale24', 'moe_combo', 'moe_ctrl(92+93)', 'wide', 'wide_scale24'):
    ds = data[name]
    ss = sorted(ds)
    if len(ss) < 5:
        continue
    print(f'--- {name} seeds {ss} ---')
    for key, fn in [
        ('val', lambda d: d['loss']['validation_final']),
        ('acc', lambda d: d['quality']['final_validation_accuracy']),
        ('top5', lambda d: d['quality']['validation_top5_accuracy']),
        ('bpb', lambda d: d['quality']['validation_bits_per_byte']),
        ('mrr', lambda d: d['quality']['validation_mrr']),
        ('ctx', lambda d: d['dynamics']['validation_context_gain']),
        ('gmean', lambda d: d['dynamics']['grad_norm_mean']),
        ('sec', lambda d: d['runtime']['seconds']),
    ]:
        vals = [fn(ds[s]) for s in ss]
        print(f'  {key:6s} mean={mean(vals):.5f} sd={std(vals):.5f}')
    for refname in ('moe_ctrl(92+93)', 'wide', 'wide_scale24'):
        delta_row(name, ds, data[refname], f'5seed {name} - {refname}')

print('\n=== fullval ===')
FV = {
    'combo': 'results/tessera_progress/102_d11_gemma4_moe/fullval_combo',
    'scale24': 'results/tessera_progress/102_d11_gemma4_moe/fullval_scale24',
}
fv = {}
for cfg, sub in FV.items():
    ds = {}
    for p in sorted(glob.glob(f'{sub}/*.json')):
        d = load(p)
        b = os.path.basename(p)
        if '_s' in b:
            seed = int(b.split('_s')[-1].split('.')[0])
        else:
            continue
        ds[seed] = d
    if ds:
        fv[cfg] = ds
        ss = sorted(ds)
        print(f'--- fullval {cfg} n={len(ss)} ---')
        for s in ss:
            d = ds[s]
            print(f"  seed {s} loss={d['loss']:.5f} acc={d['accuracy']:.5f} top5={d['top5_accuracy']:.5f} "
                  f"bpb={d['bits_per_byte']:.5f} mrr={d['mrr']:.5f} ctx={d['context_gain']:.5f}")
        for k in ['loss', 'accuracy', 'top5_accuracy', 'bits_per_byte', 'mrr', 'context_gain']:
            vals = [ds[s][k] for s in ss]
            print(f'  {k:14s} mean={mean(vals):.5f} sd={std(vals):.5f}')
print('DONE')
