param(
  [string[]]$Models = @('gemma3'),
  [int[]]$Seeds = @(1234, 1235, 1236, 1237, 1238),
  [int]$Batch = 16,
  [int]$Seq = 64,
  [int]$EvalBatches = -1
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8

$rootDir = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $rootDir '..\..')).Path
Set-Location $repo
Remove-Item Env:LLM_THREADS -ErrorAction SilentlyContinue

$eval = Join-Path $repo 'out\build\msvc-release-avx2\eval_checkpoint.exe'
$corpus = 'data\tinyshakespeare.txt'
$vocab = 'data\shakespeare-1024.bpe'
$outRoot = Join-Path $rootDir 'protocol_fullval_reference'

foreach ($model in $Models) {
  $modelDir = Join-Path $outRoot $model
  New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
  foreach ($seed in $Seeds) {
    $ckpt = "results\reference_5seeds\{0}\seed_{1}\{0}_s{1}.llmw" -f $model, $seed
    if (-not (Test-Path $ckpt)) {
      throw ("нет чекпоинта: {0}" -f $ckpt)
    }
    $json = Join-Path $modelDir ("seed_{0}.json" -f $seed)
    $log = Join-Path $modelDir ("seed_{0}.log" -f $seed)
    if (Test-Path $json) {
      Write-Output ("SKIP {0} seed={1}" -f $model, $seed)
      continue
    }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $eval $corpus $vocab $ckpt $Batch $Seq $EvalBatches $json *> $log
    $code = $LASTEXITCODE
    $sw.Stop()
    if ($code -ne 0 -or -not (Test-Path $json)) {
      throw ("eval_checkpoint не справился: {0} seed={1} exit={2}" -f $model, $seed, $code)
    }
    Write-Output ("OK {0} seed={1} elapsed={2:N1}s" -f $model, $seed, $sw.Elapsed.TotalSeconds)
  }
}
