import json, math, os

ROOT = r'C:\Users\User\source\repos\LLM'
BASE = os.path.join(ROOT, 'results', 'tessera_progress')
SEEDS = [1234, 1235, 1236, 1237, 1238]
EXPS = ['89_gemma3_control', '89_gemma3_ema', '89_gemma3_ppmi', '89_gemma3_both']

def load_metrics(exp, seed):
    p = os.path.join(BASE, exp, f'seed_{seed}', f'{exp}_s{seed}.llmw.metrics.json')
    with open(p, encoding='utf-8') as f:
        return json.load(f)

def load_fullval(exp, seed):
    p = os.path.join(BASE, exp, 'fullval', f'seed_{seed}.json')
    with open(p, encoding='utf-8') as f:
        return json.load(f)

def stats(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return m, sd

def paired_t(xs, ys):
    # ys - xs differences, t = mean / (sd/sqrt(n))
    d = [y - x for x, y in zip(xs, ys)]
    m, sd = stats(d)
    t = m / (sd / math.sqrt(len(d))) if sd > 0 else float('inf')
    return m, sd, t, sum(1 for v in d if v < 0)

data = {}
for exp in EXPS:
    data[exp] = {'metrics': {}, 'fullval': {}}
    for s in SEEDS:
        data[exp]['metrics'][s] = load_metrics(exp, s)
        data[exp]['fullval'][s] = load_fullval(exp, s)

# reference 5 seeds
ref_metrics = {}
ref_fullval = {}
for s in SEEDS:
    with open(os.path.join(ROOT, 'results', 'reference_5seeds', 'gemma3', f'seed_{s}', f'gemma3_s{s}.llmw.metrics.json'), encoding='utf-8') as f:
        ref_metrics[s] = json.load(f)
    with open(os.path.join(ROOT, 'results', 'tessera_progress', 'protocol_fullval_reference', 'gemma3', f'seed_{s}.json'), encoding='utf-8') as f:
        ref_fullval[s] = json.load(f)

def row(exp, s):
    m = data[exp]['metrics'][s]
    fv = data[exp]['fullval'][s]
    ema = m.get('ema') or {}
    emb = m.get('emb_init') or {}
    return dict(
        val=m['loss']['validation_final'],
        acc=m['quality']['final_validation_accuracy'],
        top5=m['quality']['validation_top5_accuracy'],
        bpb=m['quality']['validation_bits_per_byte'],
        ctx=m['dynamics']['validation_context_gain'],
        gmean=m['dynamics']['grad_norm_mean'],
        gfinal=m['dynamics']['grad_norm_final'],
        umean=m['dynamics']['update_ratio_mean'],
        ufinal=m['dynamics']['update_ratio_final'],
        sec=m['runtime']['seconds'],
        fullval=fv['loss'],
        fv_acc=fv['accuracy'],
        fv_top5=fv['top5_accuracy'],
        fv_bpb=fv['bits_per_byte'],
        fv_ctx=fv['context_gain'],
        ema_theta=ema.get('val_loss_theta'),
        ema_val=ema.get('val_loss_ema'),
        ema_gain=ema.get('val_gain'),
        ema_drel=ema.get('distance_rel'),
        ema_dl2=ema.get('distance_l2'),
        ema_updates=ema.get('updates'),
        emb_rms=emb.get('rms'),
        emb_zero=emb.get('zero_rows'),
        emb_cos=emb.get('cosine_with_seed'),
        emb_finite=emb.get('finite'),
    )

print('=== reference 5 seeds ===')
for s in SEEDS:
    r = row_ref = dict(val=ref_metrics[s]['loss']['validation_final'], fullval=ref_fullval[s]['loss'])
    print(s, f"{r['val']:.5f}", f"{r['fullval']:.5f}")
rv = [ref_metrics[s]['loss']['validation_final'] for s in SEEDS]
rf = [ref_fullval[s]['loss'] for s in SEEDS]
print('ref val mean/std', stats(rv), 'fullval mean/std', stats(rf))

print('\n=== per-seed val / fullval ===')
for s in SEEDS:
    print('seed', s)
    for exp in EXPS:
        r = row(exp, s)
        c = row('89_gemma3_control', s)
        print(f"  {exp:22s} val={r['val']:.5f} dCtl={r['val']-c['val']:+.5f} fullval={r['fullval']:.5f} dCtl={r['fullval']-c['fullval']:+.5f}")

print('\n=== summary 5 seeds ===')
for exp in EXPS:
    vals = [row(exp, s)['val'] for s in SEEDS]
    fvs = [row(exp, s)['fullval'] for s in SEEDS]
    mv, sv = stats(vals)
    mf, sf = stats(fvs)
    print(f"{exp:22s} val mean={mv:.5f} std={sv:.5f}  fullval mean={mf:.5f} std={sf:.5f}")

print('\n=== deltas vs control 5 seeds ===')
cvals = [row('89_gemma3_control', s)['val'] for s in SEEDS]
cfvs = [row('89_gemma3_control', s)['fullval'] for s in SEEDS]
for exp in EXPS[1:]:
    vals = [row(exp, s)['val'] for s in SEEDS]
    fvs = [row(exp, s)['fullval'] for s in SEEDS]
    dm, dsd, t, nbetter = paired_t(cvals, vals)
    fm, fsd, ft, nfb = paired_t(cfvs, fvs)
    print(f"{exp:22s} val d={dm:+.5f} sd={dsd:.5f} t={t:+.2f} better={nbetter}/5 | fullval d={fm:+.5f} sd={fsd:.5f} t={ft:+.2f} better={nfb}/5")

print('\n=== deltas vs reference 5 seeds ===')
for exp in EXPS:
    vals = [row(exp, s)['val'] for s in SEEDS]
    fvs = [row(exp, s)['fullval'] for s in SEEDS]
    dm, dsd, t, nbetter = paired_t(rv, vals)
    fm, fsd, ft, nfb = paired_t(rf, fvs)
    print(f"{exp:22s} val d={dm:+.5f} t={t:+.2f} better={nbetter}/5 | fullval d={fm:+.5f} t={ft:+.2f} better={nfb}/5")

print('\n=== means metrics 5 seeds ===')
for exp in EXPS:
    rs = [row(exp, s) for s in SEEDS]
    def mean(k): return sum(r[k] for r in rs) / len(rs)
    print(f"{exp:22s} acc={mean('acc'):.4f} top5={mean('top5'):.4f} bpb={mean('bpb'):.4f} ctx={mean('ctx'):.4f} gmean={mean('gmean'):.4f} gfinal={mean('gfinal'):.4f} umean={mean('umean'):.5f} ufinal={mean('ufinal'):.5f} sec={mean('sec'):.1f} | fullval acc={mean('fv_acc'):.4f} top5={mean('fv_top5'):.4f} bpb={mean('fv_bpb'):.4f} ctx={mean('fv_ctx'):.4f}")

print('\n=== per-seed detailed metrics ===')
for exp in EXPS:
    for s in SEEDS:
        r = row(exp, s)
        print(f"{exp:22s} {s} val={r['val']:.5f} fullval={r['fullval']:.5f} acc={r['acc']:.4f} top5={r['top5']:.4f} bpb={r['bpb']:.4f} ctx={r['ctx']:.4f} gmean={r['gmean']:.4f} gfinal={r['gfinal']:.4f} umean={r['umean']:.5f} ufinal={r['ufinal']:.5f} sec={r['sec']:.1f} ema_gain={r['ema_gain']} ema_drel={r['ema_drel']} ema_dl2={r['ema_dl2']}")

print('\n=== ema diagnostics ===')
for exp in ['89_gemma3_ema', '89_gemma3_both']:
    for s in SEEDS:
        r = row(exp, s)
        print(f"{exp:22s} {s} theta={r['ema_theta']:.5f} ema={r['ema_val']:.5f} gain={r['ema_gain']:+.5f} drel={r['ema_drel']:.5f} dl2={r['ema_dl2']:.5f} upd={r['ema_updates']}")

print('\n=== emb_init diagnostics ===')
for exp in ['89_gemma3_ppmi', '89_gemma3_both']:
    for s in SEEDS:
        r = row(exp, s)
        print(f"{exp:22s} {s} rms={r['emb_rms']:.5f} zero_rows={r['emb_zero']} cos_seed={r['emb_cos']:+.5f} finite={r['emb_finite']}")

print('\n=== 2-seed screening (1234,1235) ===')
for exp in EXPS:
    vals = [row(exp, s)['val'] for s in [1234, 1235]]
    print(exp, [round(v, 5) for v in vals], stats(vals))
