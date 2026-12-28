$ErrorActionPreference = 'Stop'
$dir = 'C:\Users\User\source\repos\LLM\results\tessera_progress\117_gemma4_wave0'
$runner = 'C:\Users\User\source\repos\LLM\results\tessera_progress\run_stage.ps1'
$driverLog = Join-Path $dir 'wave0_driver.log'

function Log([string]$text) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
  Add-Content -Path $driverLog -Value $line -Encoding UTF8
}

$exps = @(
  [pscustomobject]@{name='117_w0_wide_layer_scale_off'; preset='gemma4_wide:layer_output_scale=false'; base='gemma4'; parent='91_gemma4_wide'; lr=0.0003; clip=1.0; warmup=101},
  [pscustomobject]@{name='117_w0_wide_softcap_off'; preset='gemma4_wide:final_logit_softcapping=0'; base='gemma4'; parent='91_gemma4_wide'; lr=0.0003; clip=1.0; warmup=101},
  [pscustomobject]@{name='117_w0_wide_sliding_off'; preset='gemma4_wide:sliding_window_off=true'; base='gemma4'; parent='91_gemma4_wide'; lr=0.0003; clip=1.0; warmup=101},
  [pscustomobject]@{name='117_w0_wide_uniform_ffn192'; preset='gemma4_wide:layer_ffn_hidden=192'; base='gemma4'; parent='91_gemma4_wide'; lr=0.0003; clip=1.0; warmup=101},
  [pscustomobject]@{name='117_w0_wide_gqa2_scale24'; preset='gemma4_wide:n_kv_heads=2,attn_scale_scalar=24,layer_ffn_hidden=153:153:153:153:318:153:153:153:153:319'; base='gemma4'; parent='91_gemma4_wide'; lr=0.0003; clip=1.0; warmup=101},
  [pscustomobject]@{name='117_w0_wide_perscale'; preset='gemma4_wide:attn_scale_per_layer=true'; base='gemma4'; parent='91_gemma4_wide'; lr=0.0003; clip=1.0; warmup=101},
  [pscustomobject]@{name='117_w0_g4_lr7_clip1'; preset='gemma4'; base='gemma4'; parent='90_gemma4_ema_ppmi'; lr=0.0007; clip=1.0; warmup=101},
  [pscustomobject]@{name='117_w0_g4_lr3_clip5'; preset='gemma4'; base='gemma4'; parent='90_gemma4_ema_ppmi'; lr=0.0003; clip=5.0; warmup=101}
)

Log ("WAVE0_START experiments={0}" -f $exps.Count)
for ($i = 0; $i -lt $exps.Count; $i += 2) {
  $last = [Math]::Min($i + 1, $exps.Count - 1)
  $batch = $exps[$i..$last]
  Log ("BATCH_START {0}" -f (($batch | ForEach-Object { $_.name }) -join ' + '))
  $procs = @()
  foreach ($e in $batch) {
    $wrapper = Join-Path $dir ("run_" + $e.name + ".ps1")
    $outLog = Join-Path $dir ("out_" + $e.name + ".log")
    $text = @"
& '$runner' -Experiment '$($e.name)' -Preset '$($e.preset)' -Base '$($e.base)' -Parent '$($e.parent)' -Seeds @(1234,1235) -Steps 2000 -GradClip $($e.clip) -Lr $($e.lr) -WarmupSteps $($e.warmup) -WeightDecay 0.1 -EvalBatches 8 *> '$outLog'
exit `$LASTEXITCODE
"@
    Set-Content -Path $wrapper -Value $text -Encoding UTF8
    $p = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $wrapper) -PassThru -WindowStyle Hidden
    $procs += [pscustomobject]@{Proc=$p; Exp=$e.name}
  }
  foreach ($pp in $procs) {
    $pp.Proc.WaitForExit()
    Log ("EXP_PROC_DONE exp={0} exit={1}" -f $pp.Exp, $pp.Proc.ExitCode)
  }
  Log ("BATCH_DONE {0}" -f (($batch | ForEach-Object { $_.name }) -join ' + '))
}
Log 'WAVE0_DONE'
