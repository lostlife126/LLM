import json, glob, os, statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..', '..', '..'))
os.chdir(REPO)


def load(p):
    with open(p, encoding='utf-8-sig') as f:
        return json.load(f)


def mean(x):
    return sum(x) / len(x)


def std(x):
    return st.stdev(x) if len(x) > 1 else 0.0


def collect(pat):
    out = {}
    for p in sorted(glob.glob(pat)):
        seed = int(os.path.basename(os.path.dirname(p)).split('_')[1])
        d = load(p)
        q = d['quality']; dy = d['dynamics']
        out[seed] = {
            'val': d['loss']['validation_final'],
            'acc': q['final_validation_accuracy'],
            'top5': q['validation_top5_accuracy'],
            'bpb': q['validation_bits_per_byte'],
            'mrr': q['validation_mrr'],
            'ctx': dy['validation_context_gain'],
            'gmean': dy['grad_norm_mean'],
            'sec': d['runtime']['seconds'],
            'params': d['params']['total'],
            'model': d['model'],
        }
    return {str(k): v for k, v in sorted(out.items())}


CTRL_PATS = ['results/tessera_progress/92_gemma4_moe/seed_*/*.metrics.json',
             'results/tessera_progress/93_gemma4_moe_control/seed_*/*.metrics.json']
EXP = {
    'control': CTRL_PATS,
    'moe_ppmi_93': ['results/tessera_progress/93_gemma4_moe_ppmi/seed_*/*.metrics.json'],
    'dense_wide': ['results/tessera_progress/91_gemma4_wide/seed_*/*.metrics.json'],
    'dense_wide_scale24': ['results/tessera_progress/100_d19_attn_scale24/seed_*/*.metrics.json'],
    'moe_scale24': ['results/tessera_progress/102_moe_scale24/seed_*/*.metrics.json'],
    'moe_top1': ['results/tessera_progress/102_moe_top1/seed_*/*.metrics.json'],
    'moe_cap': ['results/tessera_progress/102_moe_cap/seed_*/*.metrics.json'],
    'moe_router': ['results/tessera_progress/102_moe_router/seed_*/*.metrics.json'],
    'moe_combo_scale24_cap': ['results/tessera_progress/102_moe_combo_scale24_cap/seed_*/*.metrics.json'],
}

all_data = {}
for name, pats in EXP.items():
    ds = {}
    for pat in pats:
        ds.update(collect(pat))
    all_data[name] = ds


def summarize(ds, seeds=None):
    ss = [str(s) for s in seeds] if seeds else sorted(ds, key=int)
    ss = [s for s in ss if s in ds]
    if not ss:
        return None
    res = {'seeds': [int(s) for s in ss], 'per_seed': {s: ds[s] for s in ss}}
    for k in ['val', 'acc', 'top5', 'bpb', 'mrr', 'ctx', 'gmean', 'sec']:
        vals = [ds[s][k] for s in ss]
        res[k] = {'mean': mean(vals), 'std': std(vals)}
    res['params'] = ds[ss[0]]['params']
    res['model'] = ds[ss[0]]['model']
    return res


def deltas(target_ds, ref_ds, seeds=None):
    ss = sorted(set(target_ds) & set(ref_ds), key=int)
    if seeds:
        ss = [str(s) for s in seeds if str(s) in ss]
    diffs = [target_ds[s]['val'] - ref_ds[s]['val'] for s in ss]
    sd = std(diffs)
    t = mean(diffs) / (sd / len(diffs) ** 0.5) if sd > 0 and len(diffs) > 1 else 0.0
    return {'seeds': [int(s) for s in ss],
            'diff': {s: target_ds[s]['val'] - ref_ds[s]['val'] for s in ss},
            'mean': mean(diffs), 'std': sd, 't': t,
            'better': sum(1 for x in diffs if x < 0), 'n': len(diffs)}


summary_2seeds = {
    'protocol': 'TinyShakespeare vocab=1024 steps=2000 batch=16 dropout=0 diagnostics_every=200 ReleaseAVX2 4threads grad_clip=1 lr=0.0003 weight_decay=0.1 eval_batches=8 warmup_steps=101',
    'seeds': [1234, 1235],
    'experiments': {},
    'deltas': {},
}
S2 = [1234, 1235]
for name in EXP:
    res = summarize(all_data[name], S2)
    if res:
        summary_2seeds['experiments'][name] = res
for name in EXP:
    if name in ('control', 'dense_wide', 'dense_wide_scale24'):
        continue
    summary_2seeds['deltas'][name] = {
        'vs_control': deltas(all_data[name], all_data['control'], S2),
        'vs_dense_wide': deltas(all_data[name], all_data['dense_wide'], S2),
        'vs_dense_wide_scale24': deltas(all_data[name], all_data['dense_wide_scale24'], S2),
    }

summary_5seeds = {
    'protocol': summary_2seeds['protocol'],
    'seeds': [1234, 1235, 1236, 1237, 1238],
    'experiments': {},
    'deltas': {},
}
for name in ('control', 'moe_ppmi_93', 'dense_wide', 'dense_wide_scale24',
             'moe_scale24', 'moe_combo_scale24_cap'):
    summary_5seeds['experiments'][name] = summarize(all_data[name])
for name in ('moe_scale24', 'moe_combo_scale24_cap'):
    summary_5seeds['deltas'][name] = {
        'vs_control': deltas(all_data[name], all_data['control']),
        'vs_dense_wide': deltas(all_data[name], all_data['dense_wide']),
        'vs_dense_wide_scale24': deltas(all_data[name], all_data['dense_wide_scale24']),
        'vs_moe_ppmi_93': deltas(all_data[name], all_data['moe_ppmi_93']),
    }

# fullval
FV_REF = {
    'control_93': 'results/tessera_progress/93_gemma4_moe_transfer/fullval_control/*.json',
    'moe_ppmi_93': 'results/tessera_progress/93_gemma4_moe_transfer/fullval_ppmi/*.json',
    'combo': 'results/tessera_progress/102_d11_gemma4_moe/fullval_combo/*.fullval.json',
    'scale24': 'results/tessera_progress/102_d11_gemma4_moe/fullval_scale24/*.fullval.json',
}
fv = {}
for name, pat in FV_REF.items():
    ds = {}
    for p in sorted(glob.glob(pat)):
        d = load(p)
        b = os.path.basename(p)
        if '_s' in b:
            seed = int(b.split('_s')[-1].split('.')[0])
        elif '.' in b and b.split('.')[0].replace('control', '').strip():
            seed = int(b.split('.')[0].replace('control', '').strip())
        else:
            continue
        ds[str(seed)] = {k: d[k] for k in ('loss', 'accuracy', 'top5_accuracy',
                                           'bits_per_byte', 'mrr', 'context_gain')}
    if ds:
        fv[name] = {
            'per_seed': ds,
            'means': {k: {'mean': mean([ds[s][k] for s in sorted(ds, key=int)]),
                          'std': std([ds[s][k] for s in sorted(ds, key=int)])}
                      for k in ('loss', 'accuracy', 'top5_accuracy',
                                'bits_per_byte', 'mrr', 'context_gain')},
        }
summary_5seeds['fullval'] = fv
for name in ('combo', 'scale24'):
    summary_5seeds['deltas']['fullval_' + name] = {
        'vs_control_93': mean([fv[name]['per_seed'][s]['loss'] - fv['control_93']['per_seed'][s]['loss'] for s in sorted(fv[name]['per_seed'], key=int)]),
        'vs_moe_ppmi_93': mean([fv[name]['per_seed'][s]['loss'] - fv['moe_ppmi_93']['per_seed'][s]['loss'] for s in sorted(fv[name]['per_seed'], key=int)]),
    }

with open(os.path.join(ROOT, 'summary_2seeds.json'), 'w', encoding='utf-8') as f:
    json.dump(summary_2seeds, f, ensure_ascii=False, indent=2)
with open(os.path.join(ROOT, 'summary_5seeds.json'), 'w', encoding='utf-8') as f:
    json.dump(summary_5seeds, f, ensure_ascii=False, indent=2)

# merge experiment.json metadata for extended runs
for exp, nseeds in (('102_moe_scale24', 5), ('102_moe_combo_scale24_cap', 5)):
    d = os.path.join(REPO, 'results', 'tessera_progress', exp)
    two = load(os.path.join(d, 'experiment_2seeds.json'))
    cur = load(os.path.join(d, 'experiment.json'))
    merged = dict(two)
    merged['seeds'] = list(range(1234, 1239)) if nseeds == 5 else two['seeds']
    merged['screening_seeds'] = two.get('seeds', [1234, 1235])
    merged['extend_seeds'] = cur.get('seeds', [1236, 1237, 1238])
    merged['note'] = 'screening 1234,1235 + extend5 1236,1237,1238; extend5 ran 2 experiments in parallel (timings inflated)'
    with open(os.path.join(d, 'experiment.json'), 'w', encoding='utf-8') as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
print('WROTE summary_2seeds.json summary_5seeds.json and merged experiment.json')
