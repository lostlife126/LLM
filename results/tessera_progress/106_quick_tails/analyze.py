import json, glob, os, statistics as st

def load(p):
    return json.load(open(p, encoding='utf-8'))

def ms(v):
    return sum(v) / len(v), (st.stdev(v) if len(v) > 1 else 0.0)

def fv(pat, seed_key):
    out = {}
    for p in sorted(glob.glob(pat)):
        d = load(p)
        b = os.path.basename(p)
        if seed_key == '_s':
            s = int(b.split('_s')[-1].split('.')[0])
        else:
            s = int(b.replace('seed_', '').split('.')[0])
        out[s] = d
    return out

def show(name, d, refs=None):
    ss = sorted(d)
    print(f'=== {name} n={len(ss)}')
    for s in ss:
        x = d[s]
        print(f"  seed {s}: loss={x['loss']:.5f} acc={x['accuracy']:.5f} top5={x['top5_accuracy']:.5f} bpb={x['bits_per_byte']:.5f} mrr={x['mrr']:.5f} ctx={x.get('context_gain', 0):.5f}")
    for key in ['loss', 'accuracy', 'top5_accuracy', 'bits_per_byte', 'mrr', 'context_gain']:
        v = [d[s][key] for s in ss]
        m, sd = ms(v)
        print(f"  MEAN {key}={m:.5f} sd={sd:.5f}")
    if refs:
        for rn, rd in refs.items():
            common = sorted(set(d) & set(rd))
            if common:
                dd = [d[s]['loss'] - rd[s]['loss'] for s in common]
                m, sd = ms(dd)
                print(f"  delta vs {rn}: " + ' '.join(f'{s}:{x:+.5f}' for s, x in zip(common, dd)) + f' mean={m:+.5f} sd={sd:.5f}')

combo = fv('results/tessera_progress/106_quick_tails/fullval_combo_ppmi/*.fullval.json', '_s')
s24 = fv('results/tessera_progress/106_quick_tails/fullval_g4_scale24/*.fullval.json', '_s')
w24 = fv('results/tessera_progress/106_quick_tails/fullval_wide_scale24/*.fullval.json', '_s')
ppmi = fv('results/tessera_progress/93_gemma4_moe_transfer/fullval_ppmi/*.fullval.json', '_s')
combo_d11 = fv('results/tessera_progress/102_d11_gemma4_moe/fullval_combo/*.fullval.json', '_s')
ctl = fv('results/tessera_progress/93_gemma4_moe_transfer/fullval_control/*.fullval.json', '_s')
s32 = fv('results/tessera_progress/101_gemma4_attn_scale/fullval_101_g4_scale32/*.fullval.json', '_s')
s24_2 = fv('results/tessera_progress/101_gemma4_attn_scale/fullval_101_g4_scale24/*.fullval.json', '_s')
s16_2 = fv('results/tessera_progress/101_gemma4_attn_scale/fullval_101_g4_scale16/*.fullval.json', '_s')
wide = fv('results/tessera_progress/91_gemma4_wide/fullval/seed_*.json', 'seed_')
ref = fv('results/tessera_progress/91_gemma4_wide/fullval_ref_gemma4/seed_*.json', 'seed_')
show('combo_ppmi fullval', combo, {'ppmi_r112': ppmi, 'd11_combo': combo_d11, 'control': ctl})
show('g4_scale24 fullval', s24, {'scale32': s32, 'scale24_2s': s24_2})
show('wide_scale24 fullval', w24, {'wide': wide, 'gemma4_ref': ref})
show('gemma4_ref fullval', ref)
show('scale32 fullval', s32)
show('scale16 2s fullval', s16_2)
