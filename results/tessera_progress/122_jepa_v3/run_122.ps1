param(
  [Parameter(Mandatory = $true)][string]$Name,
  [int[]]$Seeds = @(1234, 1235),
  [string]$SeedsCsv = '',
  [int]$Steps = 2000
)

$ErrorActionPreference = 'Stop'
if ($SeedsCsv -ne '') {
  $Seeds = @($SeedsCsv.Split(',') | ForEach-Object { [int]$_.Trim() })
}
$root = $PSScriptRoot
$stage = Join-Path $root '..\run_stage.ps1'

# Очистка всех JEPA-переменных, чтобы не утекали из родительской сессии.
Get-ChildItem Env: | Where-Object { $_.Name -like 'LLM_JEPA*' } | ForEach-Object {
  Remove-Item ("Env:" + $_.Name) -ErrorAction SilentlyContinue
}

# Общая база для 122_jepa_v3 (target/span8 по умолчанию; view-режим переопределяет).
$env:LLM_JEPA = '1'
$env:LLM_JEPA_K = '8'
$env:LLM_JEPA_DIM = '64'
$env:LLM_JEPA_EMA_BETA = '0.995'
$env:LLM_JEPA_VICREG = '0'
$env:LLM_JEPA_LOSS = '1'
$env:LLM_JEPA_LR_MULT = '5'

switch ($Name) {
  '122_jepa3_g4_span8_l005' {
    $env:LLM_JEPA_TARGET = '1'
    $env:LLM_JEPA_LAMBDA = '0.05'
  }
  '122_jepa3_g4_span8_l002' {
    $env:LLM_JEPA_TARGET = '1'
    $env:LLM_JEPA_LAMBDA = '0.02'
  }
  '122_jepa3_g4_span8_l005_ramp' {
    $env:LLM_JEPA_TARGET = '1'
    $env:LLM_JEPA_LAMBDA = '0.05'
    $env:LLM_JEPA_LAMBDA_RAMP = '500'
  }
  '122_jepa3_g4_span8_l01_early' {
    $env:LLM_JEPA_TARGET = '1'
    $env:LLM_JEPA_LAMBDA = '0.05'
    $env:LLM_JEPA_STOP = '1000'
  }
  '122_jepa3_g4_next_l005' {
    $env:LLM_JEPA_TARGET = '0'
    $env:LLM_JEPA_K = '1'
    $env:LLM_JEPA_LAMBDA = '0.05'
  }
  '122_jepa3_g4_view_self_l01' {
    $env:LLM_JEPA_VIEW = '1'
    $env:LLM_JEPA_VIEW_TARGET = 'self'
    $env:LLM_JEPA_LAMBDA = '0.1'
  }
  '122_jepa3_g4_view_self_l005' {
    $env:LLM_JEPA_VIEW = '1'
    $env:LLM_JEPA_VIEW_TARGET = 'self'
    $env:LLM_JEPA_LAMBDA = '0.05'
  }
  '122_jepa3_g4_view_self_l002' {
    $env:LLM_JEPA_VIEW = '1'
    $env:LLM_JEPA_VIEW_TARGET = 'self'
    $env:LLM_JEPA_LAMBDA = '0.02'
  }
  '122_jepa3_g4_view_ema_l01' {
    $env:LLM_JEPA_VIEW = '1'
    $env:LLM_JEPA_VIEW_TARGET = 'ema'
    $env:LLM_JEPA_LAMBDA = '0.1'
  }
  '122_jepa3_g4_infonce_next_l005' {
    $env:LLM_JEPA_TARGET = '0'
    $env:LLM_JEPA_K = '1'
    $env:LLM_JEPA_LOSS = '2'
    $env:LLM_JEPA_TEMPERATURE = '0.1'
    $env:LLM_JEPA_LAMBDA = '0.05'
  }
  '122_jepa3_g4_infonce_span8_l005' {
    $env:LLM_JEPA_TARGET = '1'
    $env:LLM_JEPA_K = '8'
    $env:LLM_JEPA_LOSS = '2'
    $env:LLM_JEPA_TEMPERATURE = '0.1'
    $env:LLM_JEPA_LAMBDA = '0.05'
  }
  default {
    throw "unknown experiment name: $Name"
  }
}

& $stage -Experiment $Name -Preset 'gemma4' -Base 'gemma4' -Parent '122_jepa_v3' `
  -Seeds $Seeds -Steps $Steps -GradClip 1.0 -Lr 0.0003 -WarmupSteps 101 `
  -WeightDecay 0.1 -EvalBatches 8
