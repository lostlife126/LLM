param(
  [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
)
$ErrorActionPreference = 'Stop'
$progress = Join-Path $Root 'results\tessera_progress'
$outDir = Join-Path $progress '109_d13_kfac'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Load-Metrics([string]$exp, [int]$seed) {
  $dir = Join-Path $progress ("{0}\seed_{1}" -f $exp, $seed)
  $file = Get-ChildItem $dir -Filter '*.metrics.json' -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $file) { return $null }
  return Get-Content $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Load-ValCsv([string]$exp, [int]$seed) {
  $dir = Join-Path $progress ("{0}\seed_{1}" -f $exp, $seed)
  $file = Get-ChildItem $dir -Filter '*.validation.csv' -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $file) { return $null }
  return Import-Csv $file.FullName
}

function Mean([double[]]$v) { return ($v | Measure-Object -Average).Average }
function Std([double[]]$v) {
  if ($v.Length -lt 2) { return 0.0 }
  $m = Mean $v
  $s = 0.0
  foreach ($x in $v) { $s += ($x - $m) * ($x - $m) }
  return [Math]::Sqrt($s / ($v.Length - 1))
}
function Round6([double]$x) { return [Math]::Round($x, 6) }

$experiments = [ordered]@{
  '28_budget_4l_wide_hd64' = @(1234, 1235)
  '65_kfac_natural_gradient' = @(1234, 1235)
  '86_small_dropout' = @(1234, 1235)
  '109_d13_kfac_until1000' = @(1234, 1235)
  '109_d13_kfac_blend' = @(1234, 1235)
  '109_d13_kfac_drop05' = @(1234, 1235)
}

$baseMeans = @{}
$summary = [ordered]@{}
$rows = @()
foreach ($exp in $experiments.Keys) {
  $perSeed = @()
  foreach ($seed in $experiments[$exp]) {
    $m = Load-Metrics $exp $seed
    if (-not $m) { continue }
    $v = [double]$m.loss.validation_final
    $entry = [ordered]@{
      seed = $seed
      val_loss = $v
      perplexity = [double]$m.loss.validation_final_perplexity
      acc = [double]$m.quality.final_validation_accuracy
      top5 = [double]$m.quality.validation_top5_accuracy
      mrr = [double]$m.quality.validation_mrr
      bpb = [double]$m.quality.validation_bits_per_byte
      train_final = [double]$m.loss.train_final
      overfit_gap = [double]$m.loss.overfit_gap_final
      grad_norm_mean = [double]$m.dynamics.grad_norm_mean
      update_ratio_mean = [double]$m.dynamics.update_ratio_mean
      context_gain = [double]$m.dynamics.validation_context_gain
      seconds = [double]$m.runtime.seconds
      optimizer_seconds = [double]$m.runtime.optimizer_seconds_total
      kfac_seconds = if ($m.kfac.enabled) { [double]$m.kfac.seconds } else { 0.0 }
      kfac_applied = [int]$m.kfac.applied_updates
      kfac_factor = [int]$m.kfac.factor_updates
      kfac_inverse = [int]$m.kfac.inverse_updates
      kfac_fallback = [int]$m.kfac.fallback_events
      kfac_until_step = [int]$m.kfac.until_step
      kfac_blend_start = [int]$m.kfac.blend_start_step
      kfac_blend_end = [int]$m.kfac.blend_end_step
      dropout = [double]$m.training.dropout
    }
    $perSeed += $entry
    $rows += [pscustomobject]$entry
  }
  $vals = [double[]]($perSeed | ForEach-Object { $_.val_loss })
  $entrySummary = [ordered]@{
    per_seed = $perSeed
    mean_val_loss = Round6 (Mean $vals)
    std_val_loss = Round6 (Std $vals)
    mean_acc = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.acc })))
    mean_top5 = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.top5 })))
    mean_mrr = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.mrr })))
    mean_bpb = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.bpb })))
    mean_overfit_gap = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.overfit_gap })))
    mean_seconds = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.seconds })))
    mean_optimizer_seconds = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.optimizer_seconds })))
    mean_kfac_seconds = Round6 (Mean ([double[]]($perSeed | ForEach-Object { $_.kfac_seconds })))
  }
  $summary[$exp] = $entrySummary
}

$baseMean = $summary['28_budget_4l_wide_hd64'].mean_val_loss
$kfacMean = $summary['65_kfac_natural_gradient'].mean_val_loss
foreach ($exp in $summary.Keys) {
  $s = $summary[$exp]
  $s['delta_vs_28_4l_mean'] = Round6 ($s.mean_val_loss - $baseMean)
  $s['delta_vs_65_kfac_mean'] = Round6 ($s.mean_val_loss - $kfacMean)
}

# Траектории валидации (loss) в контрольных точках.
$checkpoints = @(400, 800, 1200, 1600, 1800, 2000)
$trajectory = [ordered]@{}
foreach ($exp in $experiments.Keys) {
  $trajectory[$exp] = [ordered]@{}
  foreach ($seed in $experiments[$exp]) {
    $csv = Load-ValCsv $exp $seed
    if (-not $csv) { continue }
    $points = [ordered]@{}
    foreach ($step in $checkpoints) {
      $r = $csv | Where-Object { [int]$_.step -eq $step } | Select-Object -First 1
      if ($r) { $points["$step"] = [Math]::Round([double]$r.loss, 4) }
    }
    $trajectory[$exp]["$seed"] = $points
  }
}

$out = [ordered]@{
  generated = (Get-Date).ToString('s')
  baseline_28_4l = $baseMean
  baseline_65_kfac = $kfacMean
  experiments = $summary
  validation_trajectory = $trajectory
}
$out | ConvertTo-Json -Depth 8 | Set-Content -Path (Join-Path $outDir 'summary_109.json') -Encoding UTF8
$rows | Export-Csv -Path (Join-Path $outDir 'summary_109.csv') -NoTypeInformation -Encoding UTF8

Write-Output ("base28={0:N5} kfac65={1:N5}" -f $baseMean, $kfacMean)
foreach ($exp in $summary.Keys) {
  $s = $summary[$exp]
  Write-Output ("{0}: {1:N5} +- {2:N5} d28={3:+0.00000;-0.00000} d65={4:+0.00000;-0.00000} acc={5:P2} top5={6:P2} mrr={7:N4} bpb={8:N4} gap={9:N4} sec={10:N1} kfac_sec={11:N1}" -f $exp, $s.mean_val_loss, $s.std_val_loss, $s.delta_vs_28_4l_mean, $s.delta_vs_65_kfac_mean, $s.mean_acc, $s.mean_top5, $s.mean_mrr, $s.mean_bpb, $s.mean_overfit_gap, $s.mean_seconds, $s.mean_kfac_seconds)
  foreach ($p in $s.per_seed) {
    Write-Output ("    seed {0}: val={1:N5} d28={2:+0.00000;-0.00000} d65={3:+0.00000;-0.00000} acc={4:P2} top5={5:P2} mrr={6:N4} bpb={7:N4} gap={8:N4} sec={9:N1} applied={10} fallback={11}" -f $p.seed, $p.val_loss, ($p.val_loss - $baseMean), ($p.val_loss - $kfacMean), $p.acc, $p.top5, $p.mrr, $p.bpb, $p.overfit_gap, $p.seconds, $p.kfac_applied, $p.kfac_fallback)
  }
}
Write-Output '--- trajectories ---'
$trajectory | ConvertTo-Json -Depth 5
