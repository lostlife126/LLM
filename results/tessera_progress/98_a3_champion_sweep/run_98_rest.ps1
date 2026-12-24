$ErrorActionPreference = 'Stop'
$dir = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $dir '..\..\..')).Path
$helper = Join-Path $dir 'run_one_98.ps1'
$tp = Join-Path $repo 'results\tessera_progress'

# Wait for the already-running lr5e-4 and lr6e-4 stages.
foreach ($name in @('98_a3_rms2_lr5e-4', '98_a3_rms2_lr6e-4')) {
  $log = Join-Path $tp ("stage_{0}.log" -f $name)
  while (-not (Test-Path $log) -or -not (Select-String -Path $log -Pattern 'STAGE_DONE' -Quiet)) {
    Start-Sleep -Seconds 15
  }
}

function Start-Exp([string[]]$a) {
  $all = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $helper) + $a
  return Start-Process -FilePath 'powershell.exe' -ArgumentList $all -PassThru -WindowStyle Hidden
}

# Wave 2: lr8e-4 + lr1e-3.
$p1 = Start-Exp @('-Experiment', '98_a3_rms2_lr8e-4', '-Preset', 'tessera_4l_wide_hd64', '-Parent', '94_a1_rms2', '-Lr', '0.0008', '-Emb')
$p2 = Start-Exp @('-Experiment', '98_a3_rms2_lr1e-3', '-Preset', 'tessera_4l_wide_hd64', '-Parent', '94_a1_rms2', '-Lr', '0.001', '-Emb')
$p1.WaitForExit(); $p2.WaitForExit()

# Wave 3: EMA+rms2 + 3l_base.
$p1 = Start-Exp @('-Experiment', '98_a3_ema_rms2', '-Preset', 'tessera_4l_wide_hd64', '-Parent', '94_a1_rms2', '-Lr', '0.0007', '-Emb', '-Ema')
$p2 = Start-Exp @('-Experiment', '98_a3_3l_base', '-Preset', 'tessera_3l_wide_hd64', '-Parent', '28_budget_4l_wide_hd64', '-Lr', '0.0007')
$p1.WaitForExit(); $p2.WaitForExit()

# Wave 4: 3l_rms2.
$p1 = Start-Exp @('-Experiment', '98_a3_3l_rms2', '-Preset', 'tessera_3l_wide_hd64', '-Parent', '94_a1_rms2', '-Lr', '0.0007', '-Emb')
$p1.WaitForExit()

Write-Output 'ALL_98_REST_DONE'
