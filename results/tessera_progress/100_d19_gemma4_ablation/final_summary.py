import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..', '..', '..'))
os.chdir(REPO)

# name, exp_id, preset/override description
EXPERIMENTS = [
    ('ple_off', '100_d19_ple_off', 'ple_dim=0; FFN 160/320->290/450/449 (budget comp)'),
    ('shared_kv_off', '100_d19_shared_kv_off', 'shared_kv_layers=0; FFN 160/320->154/314/315 (budget comp)'),
    ('full_rope', '100_d19_full_rope', 'partial_rope=false (rope_freqs cleared; full RoPE)'),
    ('uniform_hd24', '100_d19_uniform_hd24', 'layer_head_dim=24 uniform; FFN 160/320->124/283 (budget comp)'),
    ('v_norm_off', '100_d19_v_norm_off', 'v_norm=false'),
    ('norm_gemma', '100_d19_norm_gemma', 'norm=gemma (kGemmaRmsNorm, 1+w)'),
    ('attn_scale24', '100_d19_attn_scale24', 'attn_scale_scalar=24 (scale 1/sqrt(24) vs 1.0)'),
    ('combo3', '100_d19_combo3', 'v_norm=false + shared_kv_layers=0 + partial_rope=false; FFN comp'),
    ('combo_attn_vnorm', '100_d19_combo_attn_vnorm', 'attn_scale_scalar=24 + v_norm=false'),
]


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def std(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0


def load_seed_metrics(pattern):
    out = {}
    for p in sorted(glob.glob(pattern)):
        d = load(p)
        s = int(d['training']['seed'])
        out[s] = d
    return out


def mrow(d):
    q = d['quality']
    dy = d['dynamics']
    rt = d['runtime']
    tr = d['training']
    return {
        'val': d['loss']['validation_final'],
        'acc': q['final_validation_accuracy'],
        'top5': q['validation_top5_accuracy'],
        'bpb': q['validation_bits_per_byte'],
        'ctx': dy['validation_context_gain'],
        'gmean': dy['grad_norm_mean'],
        'gfinal': dy['grad_norm_final'],
        'umean': dy['update_ratio_mean'],
        'ufinal': dy['update_ratio_final'],
        'sec': rt['seconds'],
        'params': d['params']['total'],
        'preset': d.get('preset', ''),
        'protocol_ok': (
            tr['steps_run'] == 2000 and tr['batch_size'] == 16 and
            tr['dropout'] == 0 and tr['max_learning_rate'] == 0.0003 and
            tr['grad_clip'] == 1 and tr['warmup_steps'] == 101 and
            tr['weight_decay'] == 0.1 and tr['eval_batches'] == 8),
    }


def summarize(name, data, base, g3, seeds):
    seeds = [s for s in seeds if s in data]
    vals = [mrow(data[s])['val'] for s in seeds]
    out = {'name': name, 'n': len(seeds), 'seeds': [str(s) for s in seeds]}
    if not seeds:
        return out
    first = mrow(data[seeds[0]])
    out['params'] = first['params']
    out['preset'] = first['preset']
    out['protocol_ok'] = all(mrow(data[s])['protocol_ok'] for s in seeds)
    out['per_seed'] = {str(s): mrow(data[s]) for s in seeds}
    out['val_mean'] = mean(vals)
    out['val_std'] = std(vals)
    for k in ['acc', 'top5', 'bpb', 'ctx', 'gmean', 'gfinal', 'umean', 'ufinal', 'sec']:
        xs = [mrow(data[s])[k] for s in seeds]
        out[k + '_mean'] = mean(xs)
        out[k + '_std'] = std(xs)
    dW = [mrow(data[s])['val'] - mrow(base[s])['val'] for s in seeds if s in base]
    dG = [mrow(data[s])['val'] - mrow(g3[s])['val'] for s in seeds if s in g3]
    for tag, ds in [('delta_wide', dW), ('delta_g3', dG)]:
        if ds:
            sd = std(ds)
            out[tag + '_mean'] = mean(ds)
            out[tag + '_sd'] = sd
            out[tag + '_t'] = (mean(ds) / (sd / len(ds) ** 0.5)) if sd > 1e-12 else float('inf')
            out[tag + '_better'] = f'{sum(1 for x in ds if x < 0)}/{len(ds)}'
    if dW and dG:
        gap = mean([mrow(base[s])['val'] - mrow(g3[s])['val'] for s in seeds if s in base and s in g3])
        out['gap_closing'] = (-mean(dW) / gap) if gap else float('nan')
    return out


base = load_seed_metrics('results/tessera_progress/91_gemma4_wide/seed_*/*.metrics.json')
g3 = load_seed_metrics('results/reference_5seeds/gemma3/seed_*/*.metrics.json')
experiments = {}
for name, exp_id, desc in EXPERIMENTS:
    data = load_seed_metrics(f'results/tessera_progress/{exp_id}/seed_*/*.metrics.json')
    experiments[name] = {'exp_id': exp_id, 'description': desc, 'data': data}

all_summary = {
    'refs': {
        'gemma4_wide': summarize('gemma4_wide', base, base, g3, sorted(base)),
        'gemma3': summarize('gemma3', g3, base, g3, sorted(g3)),
    },
    'experiments': {},
}
for name, info in experiments.items():
    all_summary['experiments'][name] = summarize(name, info['data'], base, g3, sorted(info['data']))
    all_summary['experiments'][name]['exp_id'] = info['exp_id']
    all_summary['experiments'][name]['description'] = info['description']

with open(os.path.join(ROOT, 'summary_all.json'), 'w', encoding='utf-8') as f:
    json.dump(all_summary, f, indent=2, ensure_ascii=False)

# Apples-to-apples 2-seed screening (seeds 1234,1235).
s2 = {'refs': {}, 'experiments': {}}
for nm, data in [('gemma4_wide', base), ('gemma3', g3)]:
    s2['refs'][nm] = summarize(nm, data, base, g3, [1234, 1235])
for name, info in experiments.items():
    s2['experiments'][name] = summarize(name, info['data'], base, g3, [1234, 1235])
with open(os.path.join(ROOT, 'summary_2seeds.json'), 'w', encoding='utf-8') as f:
    json.dump(s2, f, indent=2, ensure_ascii=False)

# 5-seed final sets.
exp5 = {n: i for n, i in experiments.items()
        if all(s in i['data'] for s in [1234, 1235, 1236, 1237, 1238])}
s5 = {'refs': {}, 'experiments': {}}
for nm, data in [('gemma4_wide', base), ('gemma3', g3)]:
    s5['refs'][nm] = summarize(nm, data, base, g3, [1234, 1235, 1236, 1237, 1238])
for name, info in exp5.items():
    s5['experiments'][name] = summarize(name, info['data'], base, g3,
                                        [1234, 1235, 1236, 1237, 1238])
with open(os.path.join(ROOT, 'summary_5seeds.json'), 'w', encoding='utf-8') as f:
    json.dump(s5, f, indent=2, ensure_ascii=False)


def fmt_table(title, summary, names, seeds_hint=''):
    print(f'\n=== {title} ===')
    print(f'{"name":18s} {"n":>2s} {"params":>8s} {"val_mean":>8s} {"val_std":>7s} '
          f'{"d_wide":>8s} {"d_g3":>8s} {"close%":>7s} {"acc":>7s} {"top5":>7s} '
          f'{"bpb":>7s} {"ctx":>7s} {"sec":>7s}')
    for nm in names:
        if nm not in summary or summary[nm].get('n', 0) == 0:
            print(f'{nm:18s}  --')
            continue
        x = summary[nm]
        print(f'{nm:18s} {x["n"]:2d} {x["params"]:8d} {x["val_mean"]:8.5f} '
              f'{x["val_std"]:7.5f} {x.get("delta_wide_mean", float("nan")):+8.5f} '
              f'{x.get("delta_g3_mean", float("nan")):+8.5f} '
              f'{100*x.get("gap_closing", float("nan")):6.1f}% '
              f'{x["acc_mean"]:7.5f} {x["top5_mean"]:7.5f} {x["bpb_mean"]:7.4f} '
              f'{x["ctx_mean"]:7.4f} {x["sec_mean"]:7.1f}')


fmt_table('2-seed screening (1234,1235)', s2['experiments'],
          ['ple_off', 'shared_kv_off', 'full_rope', 'uniform_hd24',
           'v_norm_off', 'norm_gemma', 'attn_scale24', 'combo3',
           'combo_attn_vnorm'])
print('\n2-seed refs:')
for nm in ['gemma4_wide', 'gemma3']:
    x = s2['refs'][nm]
    print(f'{nm:18s} n={x["n"]} params={x["params"]} val={x["val_mean"]:.5f} '
          f'+- {x["val_std"]:.5f}')

fmt_table('5-seed final', s5['experiments'], list(s5['experiments'].keys()))
print('\n5-seed refs:')
for nm in ['gemma4_wide', 'gemma3']:
    x = s5['refs'][nm]
    print(f'{nm:18s} n={x["n"]} params={x["params"]} val={x["val_mean"]:.5f} '
          f'+- {x["val_std"]:.5f}')

print('\n--- per-seed deltas (5-seed sets) ---')
for nm, x in s5['experiments'].items():
    line = []
    for s in [1234, 1235, 1236, 1237, 1238]:
        dv = x['per_seed'][str(s)]['val'] - mrow(base[s])['val']
        line.append(f'{s}:{dv:+.5f}')
    print(f'{nm:16s} d_wide: ' + ' '.join(line) +
          f' | mean {x["delta_wide_mean"]:+.5f} sd {x["delta_wide_sd"]:.5f} '
          f't={x["delta_wide_t"]:+.2f} better={x["delta_wide_better"]}')
    line = []
    for s in [1234, 1235, 1236, 1237, 1238]:
        dg = x['per_seed'][str(s)]['val'] - mrow(g3[s])['val']
        line.append(f'{s}:{dg:+.5f}')
    print(f'{"":16s} d_g3:   ' + ' '.join(line) +
          f' | mean {x["delta_g3_mean"]:+.5f} sd {x["delta_g3_sd"]:.5f} '
          f't={x["delta_g3_t"]:+.2f} better={x["delta_g3_better"]}')

print('\n--- protocol_ok ---')
for nm, x in all_summary['experiments'].items():
    if x.get('n', 0):
        print(f'{nm:18s} n={x["n"]} protocol_ok={x["protocol_ok"]}')
for nm in ['gemma4_wide', 'gemma3']:
    x = all_summary['refs'][nm]
    print(f'{nm:18s} n={x["n"]} protocol_ok={x["protocol_ok"]}')
