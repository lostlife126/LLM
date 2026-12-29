$ErrorActionPreference = "Stop"
Set-Location "C:\Users\User\source\repos\LLM"
$exe = "out\build\msvc-release-avx2\train.exe"
$root = "results\tessera_progress"
$driver = "$root\121_jepa_v2\driver.log"

function Clear-JepaEnv {
  $names = @("LLM_JEPA","LLM_JEPA_LAMBDA","LLM_JEPA_K","LLM_JEPA_DIM","LLM_JEPA_VICREG",
    "LLM_JEPA_EMA_BETA","LLM_JEPA_START","LLM_JEPA_TARGET","LLM_JEPA_LR_MULT",
    "LLM_JEPA_LOSS","LLM_JEPA_VICREG_MODE","LLM_JEPA_MASK_BLOCKS","LLM_JEPA_MASK_LEN",
    "LLM_JEPA_MASK_ID","LLM_JEPA_PRETRAIN_STEPS","LLM_EMA","LLM_LR","LLM_GRAD_CLIP",
    "LLM_WARMUP_STEPS","LLM_WEIGHT_DECAY","LLM_EVAL_BATCHES")
  foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
}

function Run-One($exp, $seed, $envs) {
  Clear-JepaEnv
  foreach ($k in $envs.Keys) { Set-Item "Env:$k" $envs[$k] }
  $dir = "$root\$exp\seed_$seed"
  New-Item -ItemType Directory -Force -Path $dir | Out-Null
  $ckpt = "$dir\${exp}_s${seed}.llmw"
  $log = "$dir\train.log"
  $t0 = Get-Date
  Add-Content $driver ("[{0}] RUN exp={1} seed={2}" -f $t0.ToString("yyyy-MM-dd HH:mm:ss"), $exp, $seed)
  & $exe data\tinyshakespeare.txt data\shakespeare-1024.bpe gemma4 2000 16 0 $seed $ckpt *> $log
  $code = $LASTEXITCODE
  $dt = ((Get-Date) - $t0).TotalSeconds
  Add-Content $driver ("[{0}] END exp={1} seed={2} exit={3} elapsed={4:N1}s" -f (Get-Date).ToString("yyyy-MM-dd HH:mm:ss"), $exp, $seed, $code, $dt)
  Clear-JepaEnv
}

$byol = @{ LLM_JEPA="1"; LLM_JEPA_LAMBDA="1.0"; LLM_JEPA_K="1"; LLM_JEPA_DIM="64"; LLM_JEPA_VICREG="0"; LLM_JEPA_EMA_BETA="0.995"; LLM_JEPA_TARGET="0"; LLM_JEPA_LR_MULT="5.0"; LLM_JEPA_LOSS="1"; LLM_JEPA_VICREG_MODE="0" }
$span = @{ LLM_JEPA="1"; LLM_JEPA_LAMBDA="1.0"; LLM_JEPA_K="8"; LLM_JEPA_DIM="64"; LLM_JEPA_VICREG="0"; LLM_JEPA_EMA_BETA="0.995"; LLM_JEPA_TARGET="1"; LLM_JEPA_LR_MULT="5.0"; LLM_JEPA_LOSS="1"; LLM_JEPA_VICREG_MODE="0" }
$masked = @{ LLM_JEPA="1"; LLM_JEPA_LAMBDA="1.0"; LLM_JEPA_K="1"; LLM_JEPA_DIM="64"; LLM_JEPA_VICREG="1"; LLM_JEPA_EMA_BETA="0.995"; LLM_JEPA_TARGET="2"; LLM_JEPA_LR_MULT="1"; LLM_JEPA_LOSS="0"; LLM_JEPA_VICREG_MODE="0"; LLM_JEPA_MASK_BLOCKS="3"; LLM_JEPA_MASK_LEN="6"; LLM_JEPA_MASK_ID="0"; LLM_JEPA_PRETRAIN_STEPS="1000" }

foreach ($seed in 1234, 1235) { Run-One "121_jepa2_g4_byol" $seed $byol }
foreach ($seed in 1234, 1235) { Run-One "121_jepa2_g4_span8" $seed $span }
foreach ($seed in 1234, 1235) { Run-One "121_jepa2_g4_masked" $seed $masked }
Add-Content $driver "ALL_DONE"
