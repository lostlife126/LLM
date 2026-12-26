param(
  [string]$Experiment = '111_d15_tie4',
  [string]$CompareBaseline = '28_budget_4l_wide_hd64',
  [string]$CompareTie2 = '76_iterated_single_block',
  [int[]]$Seeds = @(1234, 1235)
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8

$root = 'C:\Users\User\source\repos\LLM\results\tessera_progress'

function Read-Run([string]$exp, [int]$seed) {
  $dir = Join-Path (Join-Path $root $exp) ("seed_{0}" -f $seed)
  if (-not (Test-Path $dir)) { return $null }
  $m = Get-ChildItem $dir -Filter '*.metrics.json' | Select-Object -First 1
  if (-not $m) { return $null }
  $j = Get-Content -Encoding UTF8 -Raw $m.FullName | ConvertFrom-Json
  $row = [ordered]@{}
  $row.exp = $exp
  $row.seed = $seed
  $row.val_loss = [double]$j.loss.validation_final
  $row.ppl = [double]$j.loss.validation_final_perplexity
  $row.acc = [double]$j.quality.final_validation_accuracy
  $row.top5 = [double]$j.quality.validation_top5_accuracy
  $row.top10 = [double]$j.quality.validation_top10_accuracy
  $row.mrr = [double]$j.quality.validation_mrr
  $row.bpb = [double]$j.quality.validation_bits_per_byte
  $row.ctx_gain = [double]$j.dynamics.validation_context_gain
  $row.grad_norm_mean = [double]$j.dynamics.grad_norm_mean
  $row.grad_norm_max = [double]$j.dynamics.grad_norm_max
  $row.clip_events = [int]$j.dynamics.grad_clip_events
  $row.update_ratio = [double]$j.dynamics.update_ratio_mean
  $row.ece = [double]$j.quality.validation_ece
  $row.train_final = [double]$j.loss.train_final
  $row.overfit_gap = [double]$j.loss.overfit_gap_final
  $row.best_step = [int]$j.loss.validation_best_step
  $row.best_val = [double]$j.loss.validation_best
  $row.sec = [double]$j.runtime.seconds
  $row.peak_rss = [int64]$j.runtime.peak_rss_bytes
  $row.ckpt_bytes = [int64]$j.memory_architecture.checkpoint_bytes
  $row.params = [int64]$j.params.total
  return [pscustomobject]$row
}

function Stat($vals) {
  $a = @($vals | ForEach-Object { [double]$_ })
  $mean = ($a | Measure-Object -Average).Average
  $sum = 0.0
  foreach ($v in $a) { $sum += ($v - $mean) * ($v - $mean) }
  $std = if ($a.Count -gt 1) { [Math]::Sqrt($sum / ($a.Count - 1)) } else { 0.0 }
  return [pscustomobject]@{ mean = $mean; std = $std; n = $a.Count }
}

$all = @()
foreach ($seed in $Seeds) {
  $r = Read-Run $Experiment $seed
  if ($r) { $all += $r }
}
$base = @(); $tie2 = @()
foreach ($seed in $Seeds) {
  $rb = Read-Run $CompareBaseline $seed
  if ($rb) { $base += $rb }
  $rt = Read-Run $CompareTie2 $seed
  if ($rt) { $tie2 += $rt }
}

foreach ($r in $all) {
  $b = $base | Where-Object { $_.seed -eq $r.seed }
  if ($b) { $r | Add-Member -NotePropertyName delta_vs_28 -NotePropertyValue ($r.val_loss - $b.val_loss) }
  $t = $tie2 | Where-Object { $_.seed -eq $r.seed }
  if ($t) {
    $r | Add-Member -NotePropertyName delta_vs_76 -NotePropertyValue ($r.val_loss - $t.val_loss)
    $r | Add-Member -NotePropertyName delta_76_vs_28 -NotePropertyValue ($t.val_loss - $b.val_loss)
  }
}

$out = [ordered]@{}
$out.experiment = $Experiment
$out.seeds = $Seeds
$out.runs = $all
$out.stats = [ordered]@{}
foreach ($name in @('val_loss','ppl','acc','top5','top10','mrr','bpb','ctx_gain','grad_norm_mean','grad_norm_max','update_ratio','ece','train_final','overfit_gap','sec','peak_rss','ckpt_bytes')) {
  $out.stats[$name] = Stat ($all | ForEach-Object { $_.$name })
}
$out.stats.baseline_val_loss = Stat ($base | ForEach-Object { $_.val_loss })
$out.stats.tie2_val_loss = Stat ($tie2 | ForEach-Object { $_.val_loss })
$out.baseline_runs = $base
$out.tie2_runs = $tie2
$out.mean_delta_vs_28 = if ($all.Count -gt 0 -and $base.Count -gt 0) {
  (($all | ForEach-Object { $_.val_loss }) | Measure-Object -Average).Average -
  (($base | ForEach-Object { $_.val_loss }) | Measure-Object -Average).Average
} else { $null }
$out.mean_delta_vs_76 = if ($all.Count -gt 0 -and $tie2.Count -gt 0) {
  (($all | ForEach-Object { $_.val_loss }) | Measure-Object -Average).Average -
  (($tie2 | ForEach-Object { $_.val_loss }) | Measure-Object -Average).Average
} else { $null }

$jsonPath = Join-Path $root ("{0}\summary_2seed.json" -f $Experiment)
$out | ConvertTo-Json -Depth 6 | Set-Content -Path $jsonPath -Encoding UTF8
Write-Output "WROTE $jsonPath"
foreach ($r in $all) {
  Write-Output ("seed {0}: val={1:F5} ppl={2:F2} acc={3:P2} top5={4:P2} top10={5:P2} mrr={6:F4} bpb={7:F4} ctx={8:F4} gnorm={9:F3} ur={10:F6} sec={11:F1} rss={12} ckpt={13} params={14} d28={15:+0.00000;-0.00000} d76={16:+0.00000;-0.00000}" -f `
    $r.seed, $r.val_loss, $r.ppl, $r.acc, $r.top5, $r.top10, $r.mrr, $r.bpb, $r.ctx_gain, $r.grad_norm_mean, $r.update_ratio, $r.sec, $r.peak_rss, $r.ckpt_bytes, $r.params, $r.delta_vs_28, $r.delta_vs_76)
}
if ($out.runs.Count -gt 0) {
  $s = $out.stats
  Write-Output ("mean±std: val={0:F5}±{1:F5} ppl={2:F2} acc={3:P2} top5={4:P2} top10={5:P2} mrr={6:F4} bpb={7:F4} ctx={8:F4} gnorm={9:F3} ur={10:F6} sec={11:F1} d28={12:+0.00000;-0.00000} d76={13:+0.00000;-0.00000}" -f `
    $s.val_loss.mean, $s.val_loss.std, $s.ppl.mean, $s.acc.mean, $s.top5.mean, $s.top10.mean, $s.mrr.mean, $s.bpb.mean, $s.ctx_gain.mean, $s.grad_norm_mean.mean, $s.update_ratio.mean, $s.sec.mean, $out.mean_delta_vs_28, $out.mean_delta_vs_76)
}
