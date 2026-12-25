import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..', '..', '..'))
os.chdir(REPO)

EXPERIMENTS = [
    ('scale32', '101_g4_scale32'),
    ('scale24', '101_g4_scale24'),
    ('scale16', '101_g4_scale16'),
    ('scale32_scr', '101_g4_scale32_scr'),
]


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def std(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0


def seed_of(path):
    return int(os.path.basename(os.path.dirname(path)).split('_')[1])


def load_ref(pattern):
    out = {}
    for p in sorted(glob.glob(pattern)):
        try:
            s = seed_of(p)
        except Exception:
            continue
        out[s] = load(p)
    return out


def load_exp(exp_id):
    pat = f'results/tessera_progress/{exp_id}/seed_*/*.metrics.json'
    out = {}
    for p in sorted(glob.glob(pat)):
        try:
            s = seed_of(p)
        except Exception:
            continue
        out[s] = load(p)
    return out


def row(d):
    q = d['quality']
    dy = d['dynamics']
    rt = d['runtime']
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
        'params': d.get('params', {}).get('total'),
        'model': d.get('model', ''),
        'preset': d.get('preset', ''),
        'train_final': d['loss']['train_final'],
        'train_best': d['loss']['train_best'],
        'overfit_gap': d['loss']['overfit_gap_final'],
    }


def fmt(x, nd=5):
    return f'{x:.{nd}f}'


def stats_block(d):
    seeds = sorted(d)
    if not seeds:
        return None
    rr = {str(s): row(d[s]) for s in seeds}
    vals = [rr[str(s)]['val'] for s in seeds]
    return {
        'exp_seeds': seeds,
        'params': rr[str(seeds[0])]['params'],
        'model': rr[str(seeds[0])]['model'],
        'preset': rr[str(seeds[0])]['preset'],
        'seeds': rr,
        'val_mean': mean(vals),
        'val_std': std(vals),
    }


def paired_block(d, ref):
    seeds = sorted(set(d) & set(ref))
    if not seeds:
        return None
    ds = [row(d[s])['val'] - row(ref[s])['val'] for s in seeds]
    m = mean(ds)
    sd = std(ds)
    t = m / (sd / (len(ds) ** 0.5)) if len(ds) > 1 and sd > 0 else float('nan')
    return {
        'seeds': seeds,
        'deltas': ds,
        'mean': m,
        'sd': sd,
        't': t,
        'better': sum(1 for x in ds if x < 0),
        'n': len(ds),
    }


def load_fullval(exp_id):
    out = {}
    pat = f'results/tessera_progress/101_gemma4_attn_scale/fullval_{exp_id}/*.json'
    for p in sorted(glob.glob(pat)):
        base = os.path.basename(p)
        if '_s' not in base:
            continue
        try:
            s = int(base.rsplit('_s', 1)[1].split('.')[0])
        except Exception:
            continue
        out[s] = float(load(p)['loss'])
    return out


def load_ref_fullval():
    out = {}
    for p in sorted(glob.glob('results/tessera_progress/91_gemma4_wide/fullval_ref_gemma4/seed_*.json')):
        s = int(os.path.basename(p)[5:-5])
        out[s] = float(load(p)['loss'])
    return out


def paired_vals(a, b):
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    ds = [a[s] - b[s] for s in seeds]
    m = mean(ds)
    sd = std(ds)
    t = m / (sd / (len(ds) ** 0.5)) if len(ds) > 1 and sd > 0 else float('nan')
    return {'seeds': seeds, 'deltas': ds, 'mean': m, 'sd': sd, 't': t,
            'better': sum(1 for x in ds if x < 0), 'n': len(ds)}


ref_g4 = load_ref('results/reference_5seeds/gemma4/seed_*/*.metrics.json')
ref_g3 = load_ref('results/reference_5seeds/gemma3/seed_*/*.metrics.json')
ref_fv = load_ref_fullval()
screen_ctrl = load_ref('results/tessera_progress/90_gemma4_control/seed_*/*.metrics.json')
screen_ppmi = load_ref('results/tessera_progress/90_gemma4_ppmi/seed_*/*.metrics.json')

summary = {
    'reference_gemma4': stats_block(ref_g4),
    'reference_gemma3': stats_block(ref_g3),
    'experiments': {},
}

print('=== references ===')
for nm, d in [('gemma4', ref_g4), ('gemma3', ref_g3)]:
    b = stats_block(d)
    vals = [b['seeds'][str(s)]['val'] for s in sorted(d)]
    print(f'{nm}: params={b["params"]} n={len(vals)} '
          f'val={fmt(mean(vals))} +- {fmt(std(vals))}')
    print('  per-seed: ' + ' '.join(f'{s}={fmt(row(d[s])["val"])}' for s in sorted(d)))

gap_by_seed = {}
for s in sorted(set(ref_g4) & set(ref_g3)):
    gap_by_seed[s] = row(ref_g4[s])['val'] - row(ref_g3[s])['val']
print('ref gap gemma4-gemma3 per-seed: ' +
      ' '.join(f'{s}={v:+.5f}' for s, v in gap_by_seed.items()) +
      f'; mean={mean(list(gap_by_seed.values())):+.5f}')

for key, exp_id in EXPERIMENTS:
    d = load_exp(exp_id)
    b = stats_block(d)
    entry = {'exp_id': exp_id}
    if b is None:
        print(f'\n--- {key}: NO DATA ({exp_id}) ---')
        summary['experiments'][key] = entry
        continue
    entry.update(b)
    p4 = paired_block(d, ref_g4) if key != 'scale32_scr' else None
    p3 = paired_block(d, ref_g3) if key != 'scale32_scr' else None
    entry['vs_gemma4'] = p4
    entry['vs_gemma3'] = p3
    if p4 and p3:
        gap = mean([gap_by_seed[s] for s in p4['seeds'] if s in gap_by_seed])
        if gap:
            entry['gap_closing_fraction'] = (-p4['mean']) / gap
    fv = load_fullval(exp_id)
    if fv:
        entry['fullval'] = {
            'seeds': {str(s): fv[s] for s in sorted(fv)},
            'mean': mean(list(fv.values())),
            'std': std(list(fv.values())),
        }
        entry['fullval_vs_gemma4'] = paired_vals(fv, ref_fv)
    if key == 'scale32_scr':
        ctrl_vals = {s: row(v)['val'] for s, v in screen_ctrl.items()}
        ppmi_vals = {s: row(v)['val'] for s, v in screen_ppmi.items()}
        entry['screening_control'] = {
            'seeds': {str(s): ctrl_vals[s] for s in sorted(ctrl_vals)},
            'mean': mean(list(ctrl_vals.values())),
            'std': std(list(ctrl_vals.values())),
            'ppmi_mean': mean(list(ppmi_vals.values())),
        }
        entry['vs_screening_control'] = paired_vals(
            {s: row(d[s])['val'] for s in d}, ctrl_vals)
    summary['experiments'][key] = entry
    print(f'\n--- {key} ({exp_id}) params={b["params"]} n={len(b["exp_seeds"])} model={b["model"]} ---')
    for s in b['exp_seeds']:
        r = b['seeds'][str(s)]
        dv = r['val'] - row(ref_g4[s])['val'] if s in ref_g4 else float('nan')
        dg = r['val'] - row(ref_g3[s])['val'] if s in ref_g3 else float('nan')
        print(f'  s{s}: val={fmt(r["val"])} acc={fmt(r["acc"])} top5={fmt(r["top5"])} '
              f'bpb={fmt(r["bpb"])} ctx={fmt(r["ctx"])} sec={r["sec"]:.1f} '
              f'd_g4={dv:+.5f} d_g3={dg:+.5f}')
    print(f'  mean={fmt(b["val_mean"])} +- {fmt(b["val_std"])}')
    if p4:
        print(f'  vs gemma4: mean={p4["mean"]:+.5f} sd={p4["sd"]:.5f} '
              f't={p4["t"]:+.2f} better={p4["better"]}/{p4["n"]}')
    if p3:
        print(f'  vs gemma3: mean={p3["mean"]:+.5f} sd={p3["sd"]:.5f} '
              f't={p3["t"]:+.2f} better={p3["better"]}/{p3["n"]}')
    if 'gap_closing_fraction' in entry:
        print(f'  gap closing={entry["gap_closing_fraction"]*100:.1f}%')

with open(os.path.join(ROOT, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print('\nwrote summary.json')
