$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$seeds = @(1234, 1235, 1236, 1237, 1238)

& (Join-Path $root 'run_stage.ps1') -Experiment '28_budget_4l_wide_hd64' `
  -Preset 'tessera_4l_wide_hd64' -Base 'tessera_wide_hd64' `
  -Parent '26_budget_lr7e4_wide_hd64' -Seeds $seeds -GradClip 5.0 -Lr 0.0007
if ($LASTEXITCODE -ne 0) { throw 'stage 28_4l failed' }

& (Join-Path $root 'run_stage.ps1') -Experiment '31_budget_wide_hybrid' `
  -Preset 'tessera_wide_hybrid' -Base 'tessera_wide_hd64' `
  -Parent '26_budget_lr7e4_wide_hd64' -Seeds $seeds -GradClip 5.0 -Lr 0.0007
if ($LASTEXITCODE -ne 0) { throw 'stage 31_wide_hybrid failed' }
