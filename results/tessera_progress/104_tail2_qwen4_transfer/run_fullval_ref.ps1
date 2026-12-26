$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\User\source\repos\LLM'
Set-Location $repo
$eval = 'out\build\msvc-release-avx2\eval_checkpoint.exe'
$outDir = 'results\tessera_progress\104_tail2_qwen4_transfer\fullval_ref'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
foreach ($s in @(1234, 1235, 1236, 1237, 1238)) {
  $ckpt = "results\reference_5seeds\qwen4\seed_$s\qwen4_s$s.llmw"
  $json = Join-Path $outDir ("seed_{0}.json" -f $s)
  $log = Join-Path $outDir ("seed_{0}.log" -f $s)
  & $eval data\tinyshakespeare.txt data\shakespeare-1024.bpe $ckpt 16 64 -1 $json *> $log
  Write-Output ("seed={0} exit={1} json={2}" -f $s, $LASTEXITCODE, (Test-Path $json))
}
