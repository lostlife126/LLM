$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..\..')).Path
Set-Location $repo
$stage = Join-Path $repo 'results\tessera_progress\run_stage.ps1'
$emb = Join-Path $root 'emb_init_ppmi_r112_rms04.bin'
$driverLog = Join-Path $root 'driver.log'

function Log([string]$text) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
  Add-Content -Path $driverLog -Value $line -Encoding UTF8
  Write-Output $line
}
function Clear-AllMechEnv {
  Remove-Item Env:LLM_EMA,Env:LLM_EMA_BETA,Env:LLM_EMA_START,Env:LLM_SELF_DISTILL,Env:LLM_EMB_INIT -ErrorAction SilentlyContinue
}

Clear-AllMechEnv
Log 'START tail1 scale24_ext seeds=1236,1237,1238'
& $stage -Experiment '106_g4_scale24_ext' -Preset 'gemma4:attn_scale_scalar=24' -Base 'gemma4' -Parent '101_gemma4_attn_scale' -Seeds @(1236,1237,1238) -Steps 2000 -GradClip 1.0 -Lr 0.0003 -WarmupSteps 101 -WeightDecay 0.1 -EvalBatches 8
Log "END tail1 scale24_ext exit=$LASTEXITCODE"

Clear-AllMechEnv
Log 'START tail1 scale16_ext seeds=1236,1237,1238'
& $stage -Experiment '106_g4_scale16_ext' -Preset 'gemma4:attn_scale_scalar=16' -Base 'gemma4' -Parent '101_gemma4_attn_scale' -Seeds @(1236,1237,1238) -Steps 2000 -GradClip 1.0 -Lr 0.0003 -WarmupSteps 101 -WeightDecay 0.1 -EvalBatches 8
Log "END tail1 scale16_ext exit=$LASTEXITCODE"

Clear-AllMechEnv
$env:LLM_EMB_INIT = $emb
Log "START tail3 combo_ppmi seeds=1234..1238 emb=$emb"
& $stage -Experiment '106_g4moe_combo_ppmi' -Preset 'gemma4_moe:attn_scale_scalar=24,top_k_experts=4' -Base 'gemma4_wide' -Parent '102_d11_gemma4_moe' -Seeds @(1234,1235,1236,1237,1238) -Steps 2000 -GradClip 1.0 -Lr 0.0003 -WarmupSteps 101 -WeightDecay 0.1 -EvalBatches 8
Log "END tail3 combo_ppmi exit=$LASTEXITCODE"

Clear-AllMechEnv
Log 'ALL_DONE'
