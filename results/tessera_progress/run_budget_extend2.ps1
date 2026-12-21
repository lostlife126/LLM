$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

& (Join-Path $root 'run_stage.ps1') -Experiment '25_budget_lr6e4_wide_hd64' `
  -Preset 'tessera_wide_hd64' -Base 'tessera_wide_hd64' `
  -Parent '18_budget_lr5e4_wide_hd64' -Seeds 1234,1235,1236,1237,1238 `
  -GradClip 5.0 -Lr 0.0006
if ($LASTEXITCODE -ne 0) { throw 'stage 25 failed' }

& (Join-Path $root 'run_stage.ps1') -Experiment '26_budget_lr7e4_wide_hd64' `
  -Preset 'tessera_wide_hd64' -Base 'tessera_wide_hd64' `
  -Parent '25_budget_lr6e4_wide_hd64' -Seeds 1234,1235,1236,1237,1238 `
  -GradClip 5.0 -Lr 0.0007
if ($LASTEXITCODE -ne 0) { throw 'stage 26 failed' }

& (Join-Path $root 'run_stage.ps1') -Experiment '27_budget_lr8e4_wide_hd64' `
  -Preset 'tessera_wide_hd64' -Base 'tessera_wide_hd64' `
  -Parent '26_budget_lr7e4_wide_hd64' -Seeds 1234,1235 `
  -GradClip 5.0 -Lr 0.0008
if ($LASTEXITCODE -ne 0) { throw 'stage 27 failed' }
