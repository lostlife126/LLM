param(
  [Parameter(Mandatory = $true)][string]$Experiment,
  [Parameter(Mandatory = $true)][string]$Preset,
  [string]$Base = '',
  [string]$Parent = '',
  [string]$SeedList = '1234,1235',
  [int]$Steps = 500,
  [int]$Batch = 16,
  [double]$Dropout = 0.0,
  [double]$GradClip = 5.0,
  [double]$Lr = 0.0007,
  [double]$WeightDecay = 0.1,
  [int]$EvalBatches = 8,
  [int]$WarmupSteps = -1,
  [int]$Threads = 2,
  [int]$Parallel = 2,
  [string]$Branch = '',
  [string]$Commit = '',
  [string]$ExePath = ''
)

$ErrorActionPreference = 'Stop'
$Seeds = @($SeedList.Split(',') | ForEach-Object { [int]$_.Trim() })
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8

$scriptDir = $PSScriptRoot
$rootDir = (Resolve-Path (Join-Path $scriptDir '..')).Path
$repo = (Resolve-Path (Join-Path $scriptDir '..\..\..')).Path
Set-Location $repo

if ($ExePath) {
  $train = (Resolve-Path $ExePath).Path
} else {
  $train = Join-Path $repo 'out\build\msvc-release-avx2\train.exe'
}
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

$commit = (git rev-parse HEAD)
$curBranch = (git branch --show-current)
if (-not $Branch) { $Branch = $curBranch }
if ($Commit) { $commit = $Commit }
$inv = [Globalization.CultureInfo]::InvariantCulture
$protocolParts = @('TinyShakespeare', 'vocab=1024', "steps=$Steps",
  "batch=$Batch", "dropout=$Dropout", 'diagnostics_every=200',
  'ReleaseAVX2', "threads=$Threads")
if ($GradClip -ge 0) { $protocolParts += "grad_clip=$GradClip" }
if ($Lr -gt 0) { $protocolParts += "lr=$Lr" }
if ($WeightDecay -ge 0) { $protocolParts += "weight_decay=$WeightDecay" }
if ($EvalBatches -ge 0) { $protocolParts += "eval_batches=$EvalBatches" }
if ($WarmupSteps -ge 0) { $protocolParts += "warmup_steps=$WarmupSteps" }

$meta = [ordered]@{
  id = $Experiment
  preset = $Preset
  base = $Base
  parent = $Parent
  branch = $Branch
  git_commit = $commit
  seq_len = 'from preset max_seq_len override'
  seeds = $Seeds
  steps = $Steps
  batch = $Batch
  dropout = $Dropout
  grad_clip = $GradClip
  lr = $Lr
  weight_decay = $WeightDecay
  eval_batches = $EvalBatches
  warmup_steps = $WarmupSteps
  threads = $Threads
  protocol = ($protocolParts -join ' ')
  binary = 'out/build/msvc-release-avx2/train.exe'
}
$meta | ConvertTo-Json | Set-Content -Path (Join-Path $expDir 'experiment.json') -Encoding UTF8

$env:LLM_GRAD_CLIP = $GradClip.ToString($inv)
$env:LLM_LR = $Lr.ToString($inv)
$env:LLM_WEIGHT_DECAY = $WeightDecay.ToString($inv)
$env:LLM_EVAL_BATCHES = $EvalBatches.ToString($inv)
if ($WarmupSteps -ge 0) { $env:LLM_WARMUP_STEPS = $WarmupSteps.ToString($inv) }
else { Remove-Item Env:LLM_WARMUP_STEPS -ErrorAction SilentlyContinue }
$env:LLM_THREADS = $Threads.ToString($inv)

Log ("START experiment={0} preset={1} branch={2} commit={3} seeds={4} steps={5} batch={6} threads={7}" -f $Experiment, $Preset, $Branch, $commit, ($Seeds -join ','), $Steps, $Batch, $Threads)

$pending = New-Object System.Collections.ArrayList
$running = New-Object System.Collections.ArrayList
$failed = New-Object System.Collections.ArrayList
$results = @{}
foreach ($seed in $Seeds) {
  $runDir = Join-Path $expDir ("seed_{0}" -f $seed)
  New-Item -ItemType Directory -Force -Path $runDir | Out-Null
  $ckptRel = "results\tessera_progress\{0}\seed_{1}\{0}_s{1}.llmw" -f $Experiment, $seed
  $ckptAbs = Join-Path $repo $ckptRel
  New-Item -ItemType Directory -Force -Path (Split-Path $ckptAbs -Parent) | Out-Null
  $metricsAbs = "$ckptAbs.metrics.json"
  $logAbs = Join-Path $runDir 'train.log'
  if ((Test-Path $ckptAbs) -and (Test-Path $metricsAbs)) {
    Log ("SKIP experiment={0} seed={1} (checkpoint and metrics already exist)" -f $Experiment, $seed)
    continue
  }
  [void]$pending.Add(@{ Seed = $seed; CkptRel = $ckptRel; CkptAbs = $ckptAbs; MetricsAbs = $metricsAbs; LogAbs = $logAbs })
}

while ($pending.Count -gt 0 -or $running.Count -gt 0) {
  while ($running.Count -lt $Parallel -and $pending.Count -gt 0) {
    $job = $pending[0]
    $pending.RemoveAt(0)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $argList = @($corpus, $vocab, $Preset, "$Steps", "$Batch", "$Dropout", "$($job.Seed)", $job.CkptRel)
    $p = Start-Process -FilePath $train -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput $job.LogAbs -RedirectStandardError ($job.LogAbs + '.err')
    [void]$running.Add(@{ Job = $job; Proc = $p; Sw = $sw })
    Log ("RUN experiment={0} seed={1} preset={2} checkpoint={3}" -f $Experiment, $job.Seed, $Preset, $job.CkptRel)
  }
  Start-Sleep -Milliseconds 500
  $done = @()
  foreach ($r in $running) {
    if ($r.Proc.HasExited) {
      $r.Proc.WaitForExit()
      $r.Proc.Refresh()
      $r.Sw.Stop()
      $code = $r.Proc.ExitCode
      $metricsOk = (Test-Path $r.Job.MetricsAbs) -and ((Get-Item $r.Job.MetricsAbs).Length -gt 0)
      $codeOk = ($null -eq $code) -or ($code -eq 0)
      Log ("END experiment={0} seed={1} exit={2} elapsed={3:N1}s metrics={4}" -f $Experiment, $r.Job.Seed, $code, $r.Sw.Elapsed.TotalSeconds, $metricsOk)
      if (-not $codeOk -or -not $metricsOk) {
        [void]$failed.Add($r.Job.Seed)
      }
      $done += $r
    }
  }
  foreach ($d in $done) { $running.Remove($d) }
}
if ($failed.Count -gt 0) {
  throw ("seed(s) failed: {0}" -f ($failed -join ','))
}
Log ("STAGE_DONE experiment={0}" -f $Experiment)
