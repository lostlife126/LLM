$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..\..')).Path
Set-Location $repo
$stage = Join-Path $repo 'results\tessera_progress\run_stage.ps1'
$Seeds = @(1234, 1235)
$driverLog = Join-Path $root 'screening_driver.log'
$embRms2 = Join-Path $repo 'results\tessera_progress\94_a1_ppmi_sweep\emb_init_rms2.bin'

function Log([string]$text) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
  Add-Content -Path $driverLog -Value $line -Encoding UTF8
  Write-Output $line
}
function Clear-MechEnv {
  Remove-Item Env:LLM_EMA,Env:LLM_EMA_BETA,Env:LLM_EMA_START,Env:LLM_SELF_DISTILL,Env:LLM_EMB_INIT,Env:LLM_EMB_INIT_BLEND -ErrorAction SilentlyContinue
  Remove-Item Env:LLM_THREADS,Env:LLM_GRAD_CLIP,Env:LLM_LR,Env:LLM_WEIGHT_DECAY,Env:LLM_EVAL_BATCHES,Env:LLM_WARMUP_STEPS -ErrorAction SilentlyContinue
}

if (-not (Test-Path $embRms2)) { throw "missing emb file: $embRms2" }

$variants = @(
  @{ name='untied_base'; exp='96_a1_untied_base'; preset='tessera_4l_wide_hd64_untied'; emb=$null; blend=$null; steps=2000; base='tessera_4l_wide_hd64'; parent='28_budget_4l_wide_hd64' },
  @{ name='untied_ppmi'; exp='96_a1_untied_ppmi'; preset='tessera_4l_wide_hd64_untied'; emb=$embRms2; blend=$null; steps=2000; base='tessera_4l_wide_hd64_untied'; parent='94_a1_rms2' },
  @{ name='blend05'; exp='96_a1_blend05'; preset='tessera_4l_wide_hd64'; emb=$embRms2; blend='0.5'; steps=2000; base='tessera_4l_wide_hd64'; parent='94_a1_rms2' },
  @{ name='blend075'; exp='96_a1_blend075'; preset='tessera_4l_wide_hd64'; emb=$embRms2; blend='0.75'; steps=2000; base='tessera_4l_wide_hd64'; parent='94_a1_rms2' },
  @{ name='4000_base'; exp='96_a1_4000_base'; preset='tessera_4l_wide_hd64'; emb=$null; blend=$null; steps=4000; base='tessera_4l_wide_hd64'; parent='28_budget_4l_wide_hd64' },
  @{ name='4000_rms2'; exp='96_a1_4000_rms2'; preset='tessera_4l_wide_hd64'; emb=$embRms2; blend=$null; steps=4000; base='tessera_4l_wide_hd64'; parent='94_a1_rms2' }
)

foreach ($v in $variants) {
  Clear-MechEnv
  if ($v.emb -ne $null) {
    $env:LLM_EMB_INIT = $v.emb
  }
  if ($v.blend -ne $null) {
    $env:LLM_EMB_INIT_BLEND = $v.blend
  }
  Log "START variant=$($v.name) exp=$($v.exp) preset=$($v.preset) emb=$($env:LLM_EMB_INIT) blend=$($env:LLM_EMB_INIT_BLEND) steps=$($v.steps) seeds=$($Seeds -join ',')"
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & $stage -Experiment $v.exp -Preset $v.preset -Base $v.base -Parent $v.parent -Seeds $Seeds -Steps $v.steps -GradClip 5.0 -Lr 0.0007
  $code = $LASTEXITCODE
  $sw.Stop()
  Log "END variant=$($v.name) exp=$($v.exp) exit=$code elapsed=$([math]::Round($sw.Elapsed.TotalSeconds,1))s"
  if ($code -ne 0) { throw "variant $($v.name) failed exit=$code" }
}
Clear-MechEnv
Log "DRIVER_DONE variants=untied_base,untied_ppmi,blend05,blend075,4000_base,4000_rms2 seeds=$($Seeds -join ',')"
