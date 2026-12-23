import json, glob, os, sys, statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, '..', '..', '..'))
os.chdir(REPO)

def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)

def ref_data():
    out = {}
    for p in sorted(glob.glob('results/reference_5seeds/gemma4/seed_*/gemma4_s*.metrics.json')):
        seed = int(os.path.basename(os.path.dirname(p)).split('_')[1])
        d = load(p)
        out[seed] = d
    return out

def exp_data(exp):
    out = {}
    for p in sorted(glob.glob(f'results/tessera_progress/{exp}/seed_*/*.metrics.json')):
        seed = int(os.path.basename(os.path.dirname(p)).split('_')[1])
        d = load(p)
        out[seed] = d
    return out

def fullval_data(cfg):
    files = glob.glob(f'results/tessera_progress/90_gemma4/fullval_{cfg}/*.fullval.json')
    out = {}
    for p in sorted(files):
        seed = int(os.path.basename(p).split('_s')[-1].split('.')[0])
        out[seed] = load(p)
    return out

def val(d):
    return d['loss']['validation_final']

def mean(xs):
    return sum(xs) / len(xs)

def std(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0

def summary(d, seeds):
    vs = [val(d[s]) for s in seeds if s in d]
    return f"{mean(vs):.5f} ± {std(vs):.5f}" if vs else 'n/a'

print("=== reference 5 seeds ===")
ref = ref_data()
for s, d in sorted(ref.items()):
    print(s, f"{val(d):.5f}", d['quality']['validation_bits_per_byte'], d['runtime']['seconds'],
          'lr', d['training']['max_learning_rate'], 'clip', d['training']['grad_clip'])
seeds = sorted(ref.keys())
print('ref val mean/std', mean([val(ref[s]) for s in seeds]), std([val(ref[s]) for s in seeds]))

configs = sys.argv[1:] or ['control', 'ema', 'ppmi', 'both']
data = {}
for cfg in configs:
    exp = f"90_gemma4_{cfg}"
    data[cfg] = exp_data(exp)
    ds = data[cfg]
    if not ds:
        print(f"=== {exp}: no data ===")
        continue
    print(f"\n=== {exp} ===")
    ss = sorted(ds.keys())
    for s in ss:
        d = ds[s]
        print(f"seed {s} val={val(d):.5f} bpb={d['quality']['validation_bits_per_byte']:.5f} "
              f"acc={d['quality']['final_validation_accuracy']:.5f} top5={d['quality']['validation_top5_accuracy']:.5f} "
              f"ctx={d['dynamics']['validation_context_gain']:.5f} "
              f"gmean={d['dynamics']['grad_norm_mean']:.4f} gfinal={d['dynamics']['grad_norm_final']:.4f} "
              f"clipfrac={d['dynamics']['grad_clipped_fraction']:.4f} "
              f"umean={d['dynamics']['update_ratio_mean']:.6f} ufinal={d['dynamics']['update_ratio_final']:.6f} "
              f"sec={d['runtime']['seconds']:.1f} "
              f"ema={d.get('ema')} emb_init_rms={d.get('emb_init',{}).get('rms')} emb_rows={d.get('emb_init',{}).get('zero_rows')} "
              f"emb_cos={d.get('emb_init',{}).get('cosine_with_seed')} fin={d.get('emb_init',{}).get('finite')}")
    print(f"{exp} val mean={mean([val(ds[s]) for s in ss]):.5f} std={std([val(ds[s]) for s in ss]):.5f}")
    for key in ['final_validation_accuracy','validation_top5_accuracy','validation_bits_per_byte']:
        vals = [ds[s]['quality'][key] for s in ss]
        print(f"  {key}: {mean(vals):.5f}")
    print(f"  ctx: {mean([ds[s]['dynamics']['validation_context_gain'] for s in ss]):.5f}")
    print(f"  gmean: {mean([ds[s]['dynamics']['grad_norm_mean'] for s in ss]):.4f} "
          f"gfinal: {mean([ds[s]['dynamics']['grad_norm_final'] for s in ss]):.4f} "
          f"umean: {mean([ds[s]['dynamics']['update_ratio_mean'] for s in ss]):.6f} "
          f"ufinal: {mean([ds[s]['dynamics']['update_ratio_final'] for s in ss]):.6f} "
          f"sec: {mean([ds[s]['runtime']['seconds'] for s in ss]):.1f}")

print("\n=== deltas vs control (per seed) ===")
if 'control' in data and data['control']:
    ctl = data['control']
    for cfg in configs:
        if cfg == 'control' or not data.get(cfg):
            continue
        common = sorted(set(ctl) & set(data[cfg]))
        if not common:
            continue
        diffs = [val(data[cfg][s]) - val(ctl[s]) for s in common]
        print(f"{cfg}: " + ' '.join(f"{s}:{d:+.5f}" for s, d in zip(common, diffs)) +
              f" | meand-={mean(diffs):+.5f} std={std(diffs):.5f}"
              + (f" t={mean(diffs)/(std(diffs)/len(diffs)**0.5):.2f}" if len(diffs) > 1 and std(diffs) > 0 else '')
              + f" better={sum(1 for x in diffs if x < 0)}/{len(diffs)}")

print("\n=== fullval ===")
fv = {}
for cfg in ['control', 'ema', 'ppmi', 'both']:
    fv[cfg] = fullval_data(cfg)
    if not fv[cfg]:
        continue
    ss = sorted(fv[cfg].keys())
    print(f"--- {cfg} fullval ---")
    for s in ss:
        d = fv[cfg][s]
        print(f"seed {s} fullval={d.get('loss')} json_keys={list(d.keys())[:12]}")
if fv.get('control'):
    for cfg in ['ema', 'ppmi', 'both']:
        common = sorted(set(fv['control']) & set(fv.get(cfg, {})))
        if not common:
            continue
        def fval(x):
            return x.get('loss') if isinstance(x.get('loss'), (int, float)) else x.get('validation_loss', x.get('val_loss'))
        diffs = [fval(fv[cfg][s]) - fval(fv['control'][s]) for s in common]
        print(f"fullval {cfg} vs control: " + ' '.join(f"{s}:{d:+.5f}" for s, d in zip(common, diffs)) +
              f" | meand-={mean(diffs):+.5f} std={std(diffs):.5f} better={sum(1 for x in diffs if x < 0)}/{len(diffs)}")

