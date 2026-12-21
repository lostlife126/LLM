$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..')).Path
$inv = [Globalization.CultureInfo]::InvariantCulture
$utf8 = New-Object System.Text.UTF8Encoding($false)

function Fmt($v) {
  if ($null -eq $v) { return '' }
  if ($v -is [bool]) { if ($v) { return 'true' } else { return 'false' } }
  if ($v -is [double] -or $v -is [single] -or $v -is [decimal]) {
    $d = [double]$v
    if ([double]::IsNaN($d) -or [double]::IsInfinity($d)) { return '' }
    return $d.ToString('G9', $inv)
  }
  return [string]$v
}
function CsvCell($s) {
  $t = [string]$s
  if ($t -match '[",\r\n]') { return '"' + ($t -replace '"', '""') + '"' }
  return $t
}
function CsvLine($values) {
  return (($values | ForEach-Object { CsvCell (Fmt $_) }) -join ',')
}
function GetVal($obj, [string]$path) {
  $v = $obj
  foreach ($p in $path.Split('.')) {
    if ($null -eq $v) { return $null }
    $prop = $v.PSObject.Properties[$p]
    if ($null -eq $prop) { return $null }
    $v = $prop.Value
  }
  return $v
}
function RelPath([string]$full) {
  if ($full.StartsWith($repo + '\')) { return $full.Substring($repo.Length + 1) }
  return $full
}

# Reference means per preset from fixed reference_5seeds metrics.
$refValues = @{}
$refFiles = Get-ChildItem -Path (Join-Path $repo 'results\reference_5seeds') -Recurse -Filter '*.metrics.json' -File |
  Where-Object { $_.FullName -match '\\seed_\d+\\' }
foreach ($f in $refFiles) {
  $j = Get-Content -LiteralPath $f.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
  $p = [string]$j.preset
  $loss = [double]$j.loss.validation_final
  if (-not $refValues.ContainsKey($p)) { $refValues[$p] = @() }
  $refValues[$p] += $loss
}
$refMean = @{}
$refStd = @{}
foreach ($k in $refValues.Keys) {
  $vals = @($refValues[$k] | ForEach-Object { [double]$_ })
  $mean = ($vals | Measure-Object -Average).Average
  $std = 0.0
  if ($vals.Count -gt 1) {
    $sum = 0.0
    foreach ($v in $vals) { $sum += ($v - $mean) * ($v - $mean) }
    $std = [Math]::Sqrt($sum / ($vals.Count - 1))
  }
  $refMean[$k] = $mean
  $refStd[$k] = $std
}

$files = Get-ChildItem -Path $root -Recurse -Filter '*.metrics.json' -File |
  Where-Object { $_.FullName -match '\\seed_\d+\\' } |
  Sort-Object FullName

$rows = @()
foreach ($f in $files) {
  $j = Get-Content -LiteralPath $f.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
  $parent = Split-Path (Split-Path $f.DirectoryName -Parent) -Leaf
  $preset = [string]$j.preset
  $base = $preset
  $colon = $preset.IndexOf(':')
  if ($colon -ge 0) { $base = $preset.Substring(0, $colon) }
  $row = [ordered]@{}
  $row['experiment'] = $parent
  $row['preset'] = $preset
  $row['base'] = $base
  $row['grad_clip'] = $j.training.grad_clip
  $row['lr'] = $j.training.max_learning_rate
  $row['eval_batches'] = $j.training.eval_batches
  $row['steps'] = $j.training.steps
  $row['seed'] = $j.training.seed
  $row['val_loss'] = $j.loss.validation_final
  $row['val_ppl'] = $j.loss.validation_final_perplexity
  $row['val_accuracy'] = $j.quality.final_validation_accuracy
  $row['val_top5_accuracy'] = $j.quality.validation_top5_accuracy
  $row['val_mrr'] = $j.quality.validation_mrr
  $row['val_bpb'] = $j.quality.validation_bits_per_byte
  $row['val_ece'] = $j.quality.validation_ece
  $row['val_context_gain'] = $j.dynamics.validation_context_gain
  $row['train_loss_final'] = $j.loss.train_final
  $row['overfit_gap'] = $j.loss.overfit_gap_final
  $row['seconds'] = $j.runtime.seconds
  $row['tokens_per_second'] = $j.runtime.tokens_per_second
  $row['peak_rss_bytes'] = $j.memory_architecture.peak_rss_bytes
  $row['params_total'] = $j.params.total
  $row['kv_bytes_per_token'] = $j.memory_architecture.kv_bytes_per_token
  $row['linear_state_bytes_batch1'] = $j.memory_architecture.linear_state_bytes_batch1
  $row['grad_cosine_mean'] = $j.dynamics.grad_cosine_mean
  $row['grad_clipped_fraction'] = $j.dynamics.grad_clipped_fraction
  $row['val_best_step'] = $j.loss.validation_best_step
  $row['metrics_path'] = RelPath $f.FullName
  $row['log_path'] = RelPath (Join-Path $f.DirectoryName 'train.log')
  $rows += [pscustomobject]$row
}

$outCols = @('experiment', 'preset', 'base', 'grad_clip', 'lr', 'eval_batches', 'steps', 'seed', 'val_loss', 'val_ppl',
  'val_accuracy', 'val_top5_accuracy', 'val_mrr', 'val_bpb', 'val_ece',
  'val_context_gain', 'train_loss_final', 'overfit_gap', 'seconds',
  'tokens_per_second', 'peak_rss_bytes', 'params_total', 'kv_bytes_per_token',
  'linear_state_bytes_batch1', 'grad_cosine_mean', 'grad_clipped_fraction',
  'val_best_step', 'metrics_path', 'log_path')
$lines = New-Object System.Collections.Generic.List[string]
$lines.Add((CsvLine $outCols))
foreach ($r in $rows) {
  $vals = @()
  foreach ($c in $outCols) { $vals += $r.$c }
  $lines.Add((CsvLine $vals))
}
[IO.File]::WriteAllLines((Join-Path $root 'summary.csv'), $lines, $utf8)

$experiments = @($rows | ForEach-Object { $_.experiment } | Select-Object -Unique)
$aggCols = @('val_loss', 'val_ppl', 'val_accuracy', 'val_top5_accuracy',
  'val_mrr', 'val_bpb', 'val_context_gain', 'seconds', 'tokens_per_second',
  'peak_rss_bytes', 'grad_cosine_mean', 'grad_clipped_fraction')
$aggRows = @()
foreach ($exp in $experiments) {
  $group = @($rows | Where-Object { $_.experiment -eq $exp })
  if ($group.Count -eq 0) { continue }
  $rec = [ordered]@{}
  $rec['experiment'] = $exp
  $rec['preset'] = $group[0].preset
  $rec['base'] = $group[0].base
  $rec['grad_clip'] = $group[0].grad_clip
  $rec['lr'] = $group[0].lr
  $rec['eval_batches'] = $group[0].eval_batches
  $rec['steps'] = $group[0].steps
  $rec['n_seeds'] = $group.Count
  $rec['seeds'] = (($group | ForEach-Object { [string]$_.seed }) -join ';')
  foreach ($c in $aggCols) {
    $values = @($group | ForEach-Object { $_.$c } | Where-Object { $null -ne $_ } | ForEach-Object { [double]$_ })
    if ($values.Count -eq 0) {
      $rec["${c}_mean"] = $null
      $rec["${c}_std"] = $null
      $rec["${c}_min"] = $null
      $rec["${c}_max"] = $null
      continue
    }
    $mean = ($values | Measure-Object -Average).Average
    $min = ($values | Measure-Object -Minimum).Minimum
    $max = ($values | Measure-Object -Maximum).Maximum
    $std = 0.0
    if ($values.Count -gt 1) {
      $sum = 0.0
      foreach ($v in $values) { $sum += ($v - $mean) * ($v - $mean) }
      $std = [Math]::Sqrt($sum / ($values.Count - 1))
    }
    $rec["${c}_mean"] = $mean
    $rec["${c}_std"] = $std
    $rec["${c}_min"] = $min
    $rec["${c}_max"] = $max
  }
  $baseName = [string]$rec['base']
  if ($refMean.ContainsKey($baseName)) {
    $rec['ref_base_mean'] = $refMean[$baseName]
    $rec['delta_base'] = [double]$rec['val_loss_mean'] - [double]$refMean[$baseName]
  } else {
    $rec['ref_base_mean'] = $null
    $rec['delta_base'] = $null
  }
  if ($refMean.ContainsKey('qwen3')) {
    $rec['delta_qwen3'] = [double]$rec['val_loss_mean'] - [double]$refMean['qwen3']
  } else { $rec['delta_qwen3'] = $null }
  if ($refMean.ContainsKey('gemma2')) {
    $rec['delta_gemma2'] = [double]$rec['val_loss_mean'] - [double]$refMean['gemma2']
  } else { $rec['delta_gemma2'] = $null }
  $aggRows += [pscustomobject]$rec
}

$aggMap = @{}
foreach ($r in $aggRows) { $aggMap[$r.experiment] = $r }
foreach ($r in $aggRows) {
  $metaPath = Join-Path (Join-Path $root $r.experiment) 'experiment.json'
  $parent = ''
  if (Test-Path -LiteralPath $metaPath) {
    $meta = Get-Content -LiteralPath $metaPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($null -ne $meta.PSObject.Properties['parent']) { $parent = [string]$meta.parent }
  }
  if ($null -eq $parent) { $parent = '' }
  $deltaParent = $null
  if ($parent -ne '' -and $aggMap.ContainsKey($parent) -and $null -ne $r.val_loss_mean) {
    $deltaParent = [double]$r.val_loss_mean - [double]$aggMap[$parent].val_loss_mean
  }
  $r | Add-Member -NotePropertyName 'parent' -NotePropertyValue $parent -Force
  $r | Add-Member -NotePropertyName 'delta_parent' -NotePropertyValue $deltaParent -Force
}
$aggHeader = @('experiment', 'preset', 'base', 'grad_clip', 'lr', 'eval_batches', 'steps', 'n_seeds', 'seeds')
foreach ($c in $aggCols) {
  $aggHeader += "${c}_mean"
  $aggHeader += "${c}_std"
  $aggHeader += "${c}_min"
  $aggHeader += "${c}_max"
}
$aggHeader += @('parent', 'delta_parent', 'ref_base_mean', 'delta_base', 'delta_qwen3', 'delta_gemma2')
$aggLines = New-Object System.Collections.Generic.List[string]
$aggLines.Add((CsvLine $aggHeader))
foreach ($r in $aggRows) {
  $vals = @()
  foreach ($c in $aggHeader) { $vals += $r.$c }
  $aggLines.Add((CsvLine $vals))
}
[IO.File]::WriteAllLines((Join-Path $root 'summary_by_experiment.csv'), $aggLines, $utf8)

# Markdown summary.
$md = New-Object System.Collections.Generic.List[string]
$md.Add('# Tessera progress')
$md.Add('')
$md.Add(('Updated: ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')))
$md.Add('')
$md.Add('Primary protocol: TinyShakespeare, vocab 1024, 2000 steps, batch 16, seq 64, dropout 0, eval_batches 8, Release AVX2, 4 threads; seeds 1234-1238.')
$md.Add('Reference (Qwen/Gemma/Tessera) is frozen in `results/reference_5seeds/`.')
$md.Add('')
$md.Add('## Progress by experiment')
$md.Add('')
$md.Add('| experiment | preset | n | val loss (mean +/- std) | delta parent | delta base | delta qwen3 | delta gemma2 | ppl | acc % | top-5 % | MRR | BPB | ctx gain | sec | tok/s |')
$md.Add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
foreach ($r in $aggRows) {
  if ($null -eq $r.val_loss_mean) { continue }
  $parts = @(
    $r.experiment,
    $r.preset,
    [string]$r.n_seeds,
    (([double]$r.val_loss_mean).ToString('0.0000', $inv) + ' +/- ' + ([double]$r.val_loss_std).ToString('0.0000', $inv)),
    $(if ($null -eq $r.delta_parent) { '-' } else { ([double]$r.delta_parent).ToString('+0.0000;-0.0000', $inv) }),
    $(if ($null -eq $r.delta_base) { '-' } else { ([double]$r.delta_base).ToString('+0.0000;-0.0000', $inv) }),
    $(if ($null -eq $r.delta_qwen3) { '-' } else { ([double]$r.delta_qwen3).ToString('+0.0000;-0.0000', $inv) }),
    $(if ($null -eq $r.delta_gemma2) { '-' } else { ([double]$r.delta_gemma2).ToString('+0.0000;-0.0000', $inv) }),
    ([double]$r.val_ppl_mean).ToString('0.00', $inv),
    (([double]$r.val_accuracy_mean * 100.0).ToString('0.00', $inv)),
    (([double]$r.val_top5_accuracy_mean * 100.0).ToString('0.00', $inv)),
    ([double]$r.val_mrr_mean).ToString('0.0000', $inv),
    ([double]$r.val_bpb_mean).ToString('0.0000', $inv),
    ([double]$r.val_context_gain_mean).ToString('0.0000', $inv),
    ([double]$r.seconds_mean).ToString('0.0', $inv),
    ([double]$r.tokens_per_second_mean).ToString('0', $inv)
  )
  $md.Add('| ' + ($parts -join ' | ') + ' |')
}
$md.Add('')
$md.Add('## Per-seed val loss')
$md.Add('')
$md.Add('| experiment | s1234 | s1235 | s1236 | s1237 | s1238 | mean | std |')
$md.Add('|---|---:|---:|---:|---:|---:|---:|---:|')
$seedList = @(1234, 1235, 1236, 1237, 1238)
foreach ($r in $aggRows) {
  $group = @($rows | Where-Object { $_.experiment -eq $r.experiment })
  $cells = @($r.experiment)
  foreach ($s in $seedList) {
    $match = @($group | Where-Object { [int]$_.seed -eq $s })
    if ($match.Count -eq 0) { $cells += '-' }
    else { $cells += ([double]$match[0].val_loss).ToString('0.00000', $inv) }
  }
  $cells += ([double]$r.val_loss_mean).ToString('0.00000', $inv)
  $cells += ([double]$r.val_loss_std).ToString('0.00000', $inv)
  $md.Add('| ' + ($cells -join ' | ') + ' |')
}

# Reference anchors.
$md.Add('')
$md.Add('## Reference anchors (frozen, 5 seeds)')
$md.Add('')
$md.Add('| preset | val loss mean +/- std |')
$md.Add('|---|---:|')
foreach ($p in @('gemma1', 'gemma2', 'gemma3', 'gemma4', 'qwen2', 'qwen3', 'qwen35', 'tessera', 'tessera_long', 'tessera_shared', 'tessera_hybrid')) {
  if ($refMean.ContainsKey($p)) {
    $md.Add('| ' + $p + ' | ' + ([double]$refMean[$p]).ToString('0.0000', $inv) + ' +/- ' + ([double]$refStd[$p]).ToString('0.0000', $inv) + ' |')
  }
}

# Verification.
$missing = 0
foreach ($row in $rows) {
  $mfull = Join-Path $repo $row.metrics_path
  $base = $mfull -replace '\.metrics\.json$', ''
  $log = Join-Path $repo $row.log_path
  foreach ($f in @($base, ($base + '.resume'), $mfull, ($base + '.history.csv'), ($base + '.validation.csv'), ($base + '.layers.csv'), $log)) {
    if (-not (Test-Path -LiteralPath $f) -or (Get-Item -LiteralPath $f).Length -le 0) { $missing++ }
  }
}
$md.Add('')
$md.Add('## Verification')
$md.Add('')
$md.Add(('- runs: ' + $rows.Count))
$md.Add(('- experiments: ' + $aggRows.Count + ' (' + ($experiments -join ', ') + ')'))
$md.Add(('- missing or empty required artifacts: ' + $missing))
$md.Add('- required per run: `<exp>_s<seed>.llmw`, `.resume`, `.metrics.json`, `.history.csv`, `.validation.csv`, `.layers.csv`, `train.log`')
$md.Add('')
$md.Add('Full data: `summary.csv` (per seed), `summary_by_experiment.csv` (aggregates + deltas), experiment dirs `results/tessera_progress/<exp>/seed_<seed>/`.')
[IO.File]::WriteAllText((Join-Path $root 'summary.md'), ($md -join "`r`n"), $utf8)
Write-Output ("runs={0} experiments={1}" -f $rows.Count, $aggRows.Count)
