import json, glob, statistics, sys, os
root = os.path.join('results', 'tessera_progress')
names = sys.argv[1:]
def vals(name):
    out = {}
    for p in glob.glob(os.path.join(root, name, 'seed_*', '*.metrics.json')):
        d = json.load(open(p, encoding='utf-8'))
        seed = int(p.split('seed_')[1].split(os.sep)[0])
        out[seed] = float(d['loss']['validation_final'])
    return out
for n in names:
    v = vals(n)
    if v:
        xs = list(v.values())
        s = statistics.stdev(xs) if len(xs) > 1 else 0.0
        print(f"{n}: seeds={sorted(v)} per={[round(v[k],5) for k in sorted(v)]} mean={statistics.mean(xs):.5f} std={s:.5f}")
    else:
        print(f"{n}: (no metrics yet)")
