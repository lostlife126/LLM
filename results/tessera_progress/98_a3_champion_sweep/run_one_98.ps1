param(
  [Parameter(Mandatory = $true)][string]$Experiment,
  [Parameter(Mandatory = $true)][string]$Preset,
  [Parameter(Mandatory = $true)][string]$Parent,
  [double]$Lr = 0.0007,
  [switch]$Emb,
  [switch]$Ema
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$emb = (Resolve-Path (Join-Path $root '..\94_a1_ppmi_sweep\emb_init_rms2.bin')).Path
Remove-Item Env:LLM_EMB_INIT -ErrorAction SilentlyContinue
Remove-Item Env:LLM_EMA -ErrorAction SilentlyContinue
Remove-Item Env:LLM_EMA_BETA -ErrorAction SilentlyContinue
Remove-Item Env:LLM_EMA_START -ErrorAction SilentlyContinue
Remove-Item Env:LLM_SELF_DISTILL -ErrorAction SilentlyContinue
if ($Emb) { $env:LLM_EMB_INIT = $emb }
if ($Ema) {
  $env:LLM_EMA = '1'
  $env:LLM_EMA_BETA = '0.995'
  $env:LLM_EMA_START = '0'
  $env:LLM_SELF_DISTILL = '0'
}
& (Join-Path $root 'run_stage.ps1') -Experiment $Experiment -Preset $Preset `
  -Base $Preset -Parent $Parent -Seeds @(1234,1235) -Steps 2000 `
  -GradClip 5.0 -Lr $Lr
