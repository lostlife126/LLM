$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..')).Path
$inv = [Globalization.CultureInfo]::InvariantCulture
$utf8 = New-Object System.Text.UTF8Encoding($false)

function FamilyOf([string]$name) {
  $n = $name.ToLowerInvariant()
  if ($n -like 'gemma*') { return 'Gemma' }
  if ($n -like 'qwen*') { return 'Qwen' }
  if ($n -like 'tessera*') { return 'Tessera' }
  if ($n -like 'mistral*' -or $n -like 'mixtral*') { return 'Mistral' }
  if ($n -like 'deepseek*') { return 'DeepSeek' }
  return 'Other'
}

function Mean($values) {
  if ($values.Count -eq 0) { return [double]::NaN }
  $sum = 0.0
  foreach ($v in $values) { $sum += [double]$v }
  return $sum / $values.Count
}

function Std($values) {
  if ($values.Count -lt 2) { return 0.0 }
  $m = Mean $values
  $sum = 0.0
  foreach ($v in $values) {
    $d = [double]$v - $m
    $sum += $d * $d
  }
  return [Math]::Sqrt($sum / ($values.Count - 1))
}

function Fm($v, $fmt = '0.00000') {
  if ($null -eq $v -or [double]::IsNaN([double]$v) -or [double]::IsInfinity([double]$v)) { return '' }
  return ([double]$v).ToString($fmt, $inv)
}

function MakeRow([string]$family, [string]$label, [string]$source, [string]$preset, $list) {
  $vals = @($list | ForEach-Object { [double]$_.loss.validation_final })
  $ppls = @($vals | ForEach-Object { [Math]::Exp($_) })
  $accs = @($list | ForEach-Object { [double]$_.quality.final_validation_accuracy * 100.0 })
  $top5 = @($list | ForEach-Object { [double]$_.quality.validation_top5_accuracy * 100.0 })
  $mrr = @($list | ForEach-Object { [double]$_.quality.validation_mrr })
  $bpb = @($list | ForEach-Object { [double]$_.quality.validation_bits_per_byte })
  $ctx = @($list | ForEach-Object { [double]$_.dynamics.validation_context_gain })
  $sec = @($list | ForEach-Object { [double]$_.runtime.seconds })
  $params = [int64]$list[0].params.total
  return [pscustomobject]@{
    family = $family
    label = $label
    source = $source
    preset = $preset
    params = $params
    n = $list.Count
    val = Mean $vals
    val_std = Std $vals
    ppl = Mean $ppls
    acc = Mean $accs
    top5 = Mean $top5
    mrr = Mean $mrr
    bpb = Mean $bpb
    ctx = Mean $ctx
    sec = Mean $sec
  }
}

$rows = @()

# Frozen reference: unique presets (11 x 5 seeds).
$refGroups = @{}
Get-ChildItem -Path (Join-Path $repo 'results\reference_5seeds') -Recurse -Filter '*.metrics.json' -File |
  Where-Object { $_.FullName -match '\\seed_\d+\\' } | ForEach-Object {
    $j = Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
    $p = [string]$j.preset
    if (-not $refGroups.ContainsKey($p)) { $refGroups[$p] = @() }
    $refGroups[$p] += $j
  }
foreach ($p in $refGroups.Keys) {
  $list = @($refGroups[$p])
  if ($list.Count -ne 5) { continue }
  $rows += MakeRow (FamilyOf $p) $p 'reference_5seeds' $p $list
}

# New experiments 19-22.
foreach ($dir in (Get-ChildItem -Path $root -Directory | Where-Object { $_.Name -match '^(19|20|21|22)_' -or $_.Name -eq '28_budget_4l_wide_hd64' -or $_.Name -eq '67_polyak_ema_selfdistill' -or $_.Name -eq '70_spectral_ppmi_init' -or $_.Name -eq '87_combined_70_67' } | Sort-Object Name)) {
  $files = @(Get-ChildItem -Path $dir.FullName -Recurse -Filter '*.metrics.json' -File | Where-Object { $_.FullName -match '\\seed_\d+\\' })
  if ($files.Count -eq 0) { continue }
  $list = @()
  foreach ($f in $files) { $list += Get-Content -LiteralPath $f.FullName -Raw -Encoding UTF8 | ConvertFrom-Json }
  $p = [string]$list[0].preset
  $rows += MakeRow (FamilyOf $p) ([string]$dir.Name) 'experiment' $p $list
}

$ordered = @($rows | Sort-Object val)
$lines = @()
$lines += '# Comparison of Qwen / Gemma / Tessera / Mistral / DeepSeek'
$lines += ''
$lines += ('Updated: {0}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
$lines += ''
$lines += 'Protocol: TinyShakespeare, vocab 1024, 2000 steps, batch 16, seq 64, dropout 0, eval_batches=8, Release AVX2, 4 threads, seeds 1234-1238. Every row is 5 seeds.'
$lines += ''
$lines += '| # | family | model / experiment | params | n | val loss (mean +/- std) | ppl | acc % | top-5 % | MRR | BPB | ctx gain | sec |'
$lines += '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
$i = 0
foreach ($r in $ordered) {
  $i++
  $lines += ('| {0} | {1} | {2} | {3} | {4} | {5} +/- {6} | {7} | {8} | {9} | {10} | {11} | {12} | {13} |' -f `
    $i, $r.family, $r.label, $r.params, $r.n, (Fm $r.val), (Fm $r.val_std),
    (Fm $r.ppl '0.00'), (Fm $r.acc '0.00'), (Fm $r.top5 '0.00'),
    (Fm $r.mrr '0.0000'), (Fm $r.bpb '0.0000'), (Fm $r.ctx '0.0000'),
    (Fm $r.sec '0.0'))
}
$lines += ''
$lines += 'Per-seed data: summary.md / summary.csv; architecture details: deepseek/README.md, mistral/README.md, README.md.'
$outPath = Join-Path $root 'family_comparison.md'
[IO.File]::WriteAllLines($outPath, $lines, $utf8)
Write-Output ('wrote {0} rows={1}' -f $outPath, $ordered.Count)
