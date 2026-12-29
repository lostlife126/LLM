param(
  [Parameter(Mandatory = $true)][string]$Experiment,
  [int[]]$Seeds = @(1234, 1235, 1236, 1237, 1238),
  [string]$SeedsCsv = ''
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..\..')).Path
Set-Location $repo
if ($SeedsCsv -ne '') {
  $Seeds = @($SeedsCsv.Split(',') | ForEach-Object { [int]$_.Trim() })
}
$eval = 'out\build\msvc-release-avx2\eval_checkpoint.exe'
$outDir = Join-Path $root ("fullval_{0}" -f $Experiment)
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
foreach ($seed in $Seeds) {
  $ckpt = "results\tessera_progress\{0}\seed_{1}\{0}_s{1}.llmw" -f $Experiment, $seed
  if (-not (Test-Path $ckpt)) { throw "missing checkpoint: $ckpt" }
  $json = Join-Path $outDir ("seed_{0}.json" -f $seed)
  $log = Join-Path $outDir ("seed_{0}.log" -f $seed)
  if (Test-Path $json) {
    Write-Output ("SKIP {0} seed={1}" -f $Experiment, $seed)
    continue
  }
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & $eval 'data\tinyshakespeare.txt' 'data\shakespeare-1024.bpe' $ckpt 16 64 -1 $json *> $log
  $code = $LASTEXITCODE
  $sw.Stop()
  if ($code -ne 0 -or -not (Test-Path $json)) {
    throw ("eval_checkpoint failed: {0} seed={1} exit={2}" -f $Experiment, $seed, $code)
  }
  $j = Get-Content $json -Raw | ConvertFrom-Json
  Write-Output ("OK {0} seed={1} loss={2} elapsed={3:N1}s" -f $Experiment, $seed, $j.loss, $sw.Elapsed.TotalSeconds)
}
