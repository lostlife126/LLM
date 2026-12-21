param(
  [Parameter(Mandatory = $true)][string]$Experiment,
  [Parameter(Mandatory = $true)][string]$Preset,
  [Parameter(Mandatory = $true)][string]$Base,
  [string]$Parent = '',
  [int[]]$Seeds = @(1234, 1235, 1236, 1237, 1238),
  [int]$Steps = 2000,
  [int]$Batch = 16,
  [double]$Dropout = 0.0,
  [double]$GradClip = 0.0,
  [double]$Lr = 0.0,
  [double]$WeightDecay = 0.0,
  [int]$EvalBatches = 0,
  [int]$WarmupSteps = -1
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8

$rootDir = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $rootDir '..\..')).Path
Set-Location $repo
Remove-Item Env:LLM_THREADS -ErrorAction SilentlyContinue
Remove-Item Env:LLM_GRAD_CLIP -ErrorAction SilentlyContinue
Remove-Item Env:LLM_LR -ErrorAction SilentlyContinue
Remove-Item Env:LLM_WEIGHT_DECAY -ErrorAction SilentlyContinue
Remove-Item Env:LLM_EVAL_BATCHES -ErrorAction SilentlyContinue
Remove-Item Env:LLM_WARMUP_STEPS -ErrorAction SilentlyContinue
$inv = [Globalization.CultureInfo]::InvariantCulture
$protocolParts = @('TinyShakespeare', 'vocab=1024', "steps=$Steps",
  "batch=$Batch", "dropout=$Dropout", 'diagnostics_every=200',
  'ReleaseAVX2', '4threads')
if ($PSBoundParameters.ContainsKey('GradClip')) {
  $env:LLM_GRAD_CLIP = $GradClip.ToString($inv)
  $protocolParts += "grad_clip=$GradClip"
}
if ($PSBoundParameters.ContainsKey('Lr')) {
  $env:LLM_LR = $Lr.ToString($inv)
  $protocolParts += "lr=$Lr"
}
if ($PSBoundParameters.ContainsKey('WeightDecay')) {
  $env:LLM_WEIGHT_DECAY = $WeightDecay.ToString($inv)
  $protocolParts += "weight_decay=$WeightDecay"
}
if ($PSBoundParameters.ContainsKey('EvalBatches')) {
  $env:LLM_EVAL_BATCHES = $EvalBatches.ToString($inv)
  $protocolParts += "eval_batches=$EvalBatches"
}
if ($PSBoundParameters.ContainsKey('WarmupSteps')) {
  $env:LLM_WARMUP_STEPS = $WarmupSteps.ToString($inv)
  $protocolParts += "warmup_steps=$WarmupSteps"
}

$train = Join-Path $repo 'out\build\msvc-release-avx2\train.exe'
$corpus = 'data\tinyshakespeare.txt'
$vocab = 'data\shakespeare-1024.bpe'
$expDir = Join-Path $rootDir $Experiment
New-Item -ItemType Directory -Force -Path $expDir | Out-Null
$stageLog = Join-Path $rootDir ("stage_{0}.log" -f $Experiment)

function Log([string]$text) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
  Add-Content -Path $stageLog -Value $line -Encoding UTF8
  Write-Output $line
}

$meta = [ordered]@{
  id = $Experiment
  preset = $Preset
  base = $Base
  parent = $Parent
  seeds = $Seeds
  steps = $Steps
  batch = $Batch
  dropout = $Dropout
  protocol = ($protocolParts -join ' ')
  binary = 'out/build/msvc-release-avx2/train.exe'
}
$meta | ConvertTo-Json | Set-Content -Path (Join-Path $expDir 'experiment.json') -Encoding UTF8

Log ("START experiment={0} preset={1} base={2} seeds={3} steps={4} batch={5} dropout={6}" -f $Experiment, $Preset, $Base, ($Seeds -join ','), $Steps, $Batch, $Dropout)

foreach ($seed in $Seeds) {
  $runDir = Join-Path $expDir ("seed_{0}" -f $seed)
  New-Item -ItemType Directory -Force -Path $runDir | Out-Null
  $ckptRel = "results\tessera_progress\{0}\seed_{1}\{0}_s{1}.llmw" -f $Experiment, $seed
  $ckptAbs = Join-Path $repo $ckptRel
  $metricsAbs = "$ckptAbs.metrics.json"
  $logAbs = Join-Path $runDir 'train.log'
  if ((Test-Path $ckptAbs) -and (Test-Path $metricsAbs)) {
    Log ("SKIP experiment={0} seed={1} (checkpoint and metrics already exist)" -f $Experiment, $seed)
    continue
  }
  Log ("RUN experiment={0} seed={1} preset={2} checkpoint={3}" -f $Experiment, $seed, $Preset, $ckptRel)
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & $train $corpus $vocab $Preset $Steps $Batch $Dropout $seed $ckptRel *> $logAbs
  $code = $LASTEXITCODE
  $sw.Stop()
  $metricsOk = Test-Path $metricsAbs
  Log ("END experiment={0} seed={1} exit={2} elapsed={3:N1}s metrics={4}" -f $Experiment, $seed, $code, $sw.Elapsed.TotalSeconds, $metricsOk)
  if ($code -ne 0 -or -not $metricsOk) {
    throw ("seed {0} failed: exit={1}, metrics exists={2}" -f $seed, $code, $metricsOk)
  }
}

Log ("STAGE_DONE experiment={0}" -f $Experiment)
