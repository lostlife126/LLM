param(
  [string[]]$Configs = @('control','ema','ppmi','both'),
  [int[]]$Seeds = @(1234,1235)
)

$ErrorActionPreference = 'Stop'
$root = 'C:\Users\User\source\repos\LLM'
$progress = Join-Path $root 'results\tessera_progress'
$runStage = Join-Path $progress 'run_stage.ps1'
$ppmiPath = Join-Path $progress '70_spectral_ppmi_init\emb_init_ppmi.bin'
$driverLog = Join-Path $progress '89_gemma3\driver.log'

function DLog([string]$t) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $t
  Add-Content -Path $driverLog -Value $line -Encoding UTF8
  Write-Output $line
}

function Clear-MechEnv {
  foreach ($n in @('LLM_EMA','LLM_EMA_BETA','LLM_EMA_START','LLM_SELF_DISTILL','LLM_EMB_INIT')) {
    Remove-Item ("Env:{0}" -f $n) -ErrorAction SilentlyContinue
  }
}

$map = [ordered]@{
  'control' = '89_gemma3_control'
  'ema'     = '89_gemma3_ema'
  'ppmi'    = '89_gemma3_ppmi'
  'both'    = '89_gemma3_both'
}

foreach ($cfg in $Configs) {
  $exp = $map[$cfg]
  if (-not $exp) { throw "unknown config: $cfg" }
  Clear-MechEnv
  if ($cfg -eq 'ema' -or $cfg -eq 'both') {
    $env:LLM_EMA = '1'
    $env:LLM_EMA_BETA = '0.995'
    $env:LLM_EMA_START = '0'
    $env:LLM_SELF_DISTILL = '0'
  }
  if ($cfg -eq 'ppmi' -or $cfg -eq 'both') {
    $env:LLM_EMB_INIT = $ppmiPath
  }
  DLog ("START cfg={0} exp={1} seeds={2}" -f $cfg, $exp, ($Seeds -join ','))
  & $runStage -Experiment $exp -Preset 'gemma3' -Base 'gemma3' -Parent 'reference_5seeds/gemma3' -Seeds $Seeds -GradClip 5.0 -Lr 0.0007
  DLog ("END cfg={0} exp={1} exit={2}" -f $cfg, $exp, $LASTEXITCODE)
}
Clear-MechEnv
DLog ("DRIVER_DONE configs={0} seeds={1}" -f ($Configs -join ','), ($Seeds -join ','))
