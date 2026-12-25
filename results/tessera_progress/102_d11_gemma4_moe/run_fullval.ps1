$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..\..')).Path
Set-Location $repo
$ev = 'out\build\msvc-release-avx2\eval_checkpoint.exe'
$corpus = 'data\tinyshakespeare.txt'
$vocab = 'data\shakespeare-1024.bpe'

function Run-Fullval([string]$cfg, [string]$name, [string]$ckpt) {
  $dir = Join-Path $root "fullval_$cfg"
  New-Item -ItemType Directory -Force -Path $dir | Out-Null
  $json = Join-Path $dir ($name + '.fullval.json')
  $log = Join-Path $dir ("fullval_" + $name + '.log')
  & $ev $corpus $vocab $ckpt 16 64 -1 $json *> $log
  $code = $LASTEXITCODE
  Write-Output "FULLVAL cfg=$cfg name=$name exit=$code json=$(Test-Path $json)"
}

foreach ($cfg in @('combo', 'scale24')) {
  if ($cfg -eq 'combo') { $exp = '102_moe_combo_scale24_cap' } else { $exp = '102_moe_scale24' }
  for ($s = 1234; $s -le 1238; $s++) {
    $ckpt = "results\tessera_progress\$exp\seed_$s\${exp}_s$s.llmw"
    Run-Fullval $cfg ("${cfg}_s$s") $ckpt
  }
}
Write-Output 'FULLVAL_DONE'
