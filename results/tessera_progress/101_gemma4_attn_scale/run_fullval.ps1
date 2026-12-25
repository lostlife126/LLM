param(
  [Parameter(Mandatory = $true)][string]$Experiment,
  [int[]]$Seeds = @(1234, 1235, 1236, 1237, 1238)
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..\..')).Path
Set-Location $repo
$ev = Join-Path $repo 'out\build\msvc-release-avx2\eval_checkpoint.exe'
$corpus = 'data\tinyshakespeare.txt'
$vocab = 'data\shakespeare-1024.bpe'
$outDir = Join-Path $root ("fullval_$Experiment")
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
foreach ($seed in $Seeds) {
  $ckpt = "results\tessera_progress\$Experiment\seed_$seed\${Experiment}_s$seed.llmw"
  if (-not (Test-Path $ckpt)) { throw "missing checkpoint: $ckpt" }
  $json = Join-Path $outDir ("{0}_s{1}.fullval.json" -f $Experiment, $seed)
  $log = Join-Path $outDir ("fullval_s{0}.log" -f $seed)
  & $ev $corpus $vocab $ckpt 16 64 -1 $json *> $log
  $code = $LASTEXITCODE
  Write-Output ("FULLVAL exp={0} seed={1} exit={2} json={3}" -f $Experiment, $seed, $code, (Test-Path $json))
  if ($code -ne 0) { throw "fullval failed: $Experiment seed=$seed exit=$code" }
}
Write-Output ("FULLVAL_DONE exp={0}" -f $Experiment)
