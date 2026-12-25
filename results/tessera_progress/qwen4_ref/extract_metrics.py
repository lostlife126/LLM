import json, math, os, csv, statistics

repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
base = os.path.join(repo, 'results', 'reference_5seeds', 'qwen4')
seeds = [1234, 1235, 1236, 1237, 1238]

rows = []
for s in seeds:
    p = os.path.join(base, f'seed_{s}', f'qwen4_s{s}.llmw.metrics.json')
    with open(p, 'r', encoding='utf-8') as f:
        j = json.load(f)
    rows.append({
        'seed': s,
        'metrics_path': os.path.relpath(p, repo),
        'protocol': {
            'steps': j['training']['steps'],
            'steps_run': j['training']['steps_run'],
            'batch_size': j['training']['batch_size'],
            'seq_len': j['training']['seq_len'],
            'dropout': j['training']['dropout'],
            'max_learning_rate': j['training']['max_learning_rate'],
            'warmup_steps': j['training']['warmup_steps'],
            'weight_decay': j['training']['weight_decay'],
            'grad_clip': j['training']['grad_clip'],
            'eval_batches': j['training']['eval_batches'],
            'diagnostics_every': j['training']['diagnostics_every'],
            'validation_tokens_evaluated': j['training']['validation_tokens_evaluated'],
            'threads': j['run_info']['threads'],
            'git_commit': j['run_info']['git_commit'],
            'timestamp': j['run_info']['timestamp'],
        },
        'config': {
            'n_layers': j['config']['n_layers'],
            'd_model': j['config']['d_model'],
            'n_heads': j['config']['n_heads'],
            'n_kv_heads': j['config']['n_kv_heads'],
            'head_dim': j['config']['head_dim'],
            'params_total': j['params']['total'],
            'params_trainable': j['params']['trainable'],
        },
        'memory': {
            'kv_bytes_per_token': j['memory_architecture']['kv_bytes_per_token'],
            'kv_bytes_max_context_windowed': j['memory_architecture']['kv_bytes_max_context_windowed'],
            'kv_bytes_full_alloc_current': j['memory_architecture']['kv_bytes_full_alloc_current'],
            'linear_state_bytes_batch1': j['memory_architecture']['linear_state_bytes_batch1'],
            'peak_rss_bytes': j['memory_architecture']['peak_rss_bytes'],
            'weights_mb': j['params']['weights_mb'],
            'checkpoint_bytes': j['params']['checkpoint_bytes'],
        },
        'metrics': {
            'train_loss_final': j['loss']['train_final'],
            'val_loss': j['loss']['validation_final'],
            'val_best': j['loss']['validation_best'],
            'val_best_step': j['loss']['validation_best_step'],
            'val_ppl': math.exp(j['loss']['validation_final']),
            'val_ppl_reported': j['loss']['validation_final_perplexity'],
            'overfit_gap': j['loss']['overfit_gap_final'],
            'val_acc': j['quality']['final_validation_accuracy'] * 100.0,
            'val_top5': j['quality']['validation_top5_accuracy'] * 100.0,
            'val_top10': j['quality']['validation_top10_accuracy'] * 100.0,
            'val_mrr': j['quality']['validation_mrr'],
            'val_mean_rank': j['quality']['validation_mean_rank'],
            'val_ece': j['quality']['validation_ece'],
            'val_brier': j['quality']['validation_brier'],
            'val_bpb': j['quality']['validation_bits_per_byte'],
            'val_entropy': j['quality']['final_validation_prediction_entropy'],
            'ctx_gain': j['dynamics']['validation_context_gain'],
            'grad_cosine_mean': j['dynamics']['grad_cosine_mean'],
            'grad_clipped_fraction': j['dynamics']['grad_clipped_fraction'],
            'grad_norm_mean': j['dynamics']['grad_norm_mean'],
            'update_ratio_mean': j['dynamics']['update_ratio_mean'],
            'seconds': j['runtime']['seconds'],
            'tokens_processed': j['runtime']['tokens_processed'],
            'steps_per_second': j['runtime']['steps_per_second'],
            'tokens_per_second': j['runtime']['tokens_per_second'],
            'approx_avg_gflops': j['runtime']['approx_avg_gflops'],
            'forward_seconds_total': j['runtime']['forward_seconds_total'],
            'backward_seconds_total': j['runtime']['backward_seconds_total'],
            'validation_seconds_total': j['runtime']['validation_seconds_total'],
        },
    })

def mean(xs):
    return sum(xs) / len(xs)

def samplestd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

agg_keys = ['val_loss', 'val_ppl', 'val_acc', 'val_top5', 'val_top10', 'val_mrr', 'val_ece',
            'val_brier', 'val_bpb', 'ctx_gain', 'seconds', 'tokens_per_second',
            'steps_per_second', 'approx_avg_gflops', 'grad_cosine_mean',
            'grad_clipped_fraction', 'grad_norm_mean', 'update_ratio_mean',
            'overfit_gap', 'val_best', 'val_best_step', 'train_loss_final']
agg = {}
for k in agg_keys:
    xs = [r['metrics'][k] for r in rows]
    if k == 'val_best_step':
        xs = [float(x) for x in xs]
    agg[k] = {'mean': mean(xs), 'std': samplestd(xs), 'min': min(xs), 'max': max(xs)}

out = {
    'preset': 'qwen4',
    'protocol_expected': {
        'steps': 2000, 'batch_size': 16, 'seq_len': 64, 'dropout': 0.0,
        'eval_batches': 8, 'diagnostics_every': 200, 'max_learning_rate': 0.0003,
        'warmup_steps': 101, 'weight_decay': 0.1, 'grad_clip': 1.0, 'threads': 4,
    },
    'seeds': rows,
    'aggregate': agg,
}

outdir = os.path.dirname(__file__)
with open(os.path.join(outdir, 'metrics_extract.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

with open(os.path.join(outdir, 'metrics_extract.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['seed', 'val_loss', 'val_best', 'val_best_step', 'val_ppl', 'val_acc_pct',
                'val_top5_pct', 'val_top10_pct', 'val_mrr', 'val_ece', 'val_brier', 'val_bpb',
                'ctx_gain', 'seconds', 'tok_s', 'steps_per_sec', 'avg_gflops',
                'grad_cos', 'clip_frac', 'overfit_gap', 'train_loss_final'])
    for r in rows:
        m = r['metrics']
        w.writerow([r['seed'], m['val_loss'], m['val_best'], m['val_best_step'], m['val_ppl'],
                    m['val_acc'], m['val_top5'], m['val_top10'], m['val_mrr'], m['val_ece'],
                    m['val_brier'], m['val_bpb'], m['ctx_gain'], m['seconds'],
                    m['tokens_per_second'], m['steps_per_second'], m['approx_avg_gflops'],
                    m['grad_cosine_mean'], m['grad_clipped_fraction'], m['overfit_gap'],
                    m['train_loss_final']])

print('protocol check:')
for s in rows:
    p = s['protocol']
    exp = out['protocol_expected']
    ok = all(abs(p[k] - exp[k]) < 1e-12 for k in ['steps', 'batch_size', 'seq_len', 'dropout',
             'eval_batches', 'diagnostics_every', 'max_learning_rate', 'warmup_steps',
             'weight_decay', 'grad_clip', 'threads']) and p['steps_run'] == 2000
    print(s['seed'], 'OK' if ok else 'MISMATCH', p)
print('per-seed:')
for r in rows:
    m = r['metrics']
    print(r['seed'], f"val={m['val_loss']:.5f} ppl={m['val_ppl']:.2f} acc={m['val_acc']:.2f} top5={m['val_top5']:.2f} mrr={m['val_mrr']:.4f} bpb={m['val_bpb']:.4f} ece={m['val_ece']:.4f} brier={m['val_brier']:.4f} ctx={m['ctx_gain']:.4f} sec={m['seconds']:.1f} tok/s={m['tokens_per_second']:.0f}")
print('aggregate mean +/- std:')
for k in agg_keys:
    print(f"{k}: {agg[k]['mean']:.6f} +/- {agg[k]['std']:.6f} (min {agg[k]['min']:.6f} max {agg[k]['max']:.6f})")
