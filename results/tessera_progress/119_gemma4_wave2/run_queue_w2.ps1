$ErrorActionPreference = 'Stop'
$root = 'C:\Users\User\source\repos\LLM'
$tp = Join-Path $root 'results\tessera_progress'
$run = Join-Path $tp 'run_stage.ps1'
$log = Join-Path $tp '119_gemma4_wave2\queue_w2.log'
$ppmi = 'results\tessera_progress\106_quick_tails\emb_init_ppmi_r112_rms04.bin'

function Log([string]$m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) -Encoding UTF8 }

Log 'QUEUE_WAIT_START'
while (Get-Process train -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 15 }
Log 'QUEUE_OLD_DONE'
$src = Join-Path $root 'out\build\w2rel'
$dst = Join-Path $root 'out\build\msvc-release-avx2'
for ($i = 0; $i -lt 20; $i++) {
  try {
    Copy-Item (Join-Path $src 'train.exe') (Join-Path $dst 'train.exe') -Force
    Copy-Item (Join-Path $src 'eval_checkpoint.exe') (Join-Path $dst 'eval_checkpoint.exe') -Force
    Log 'BINARIES_UPDATED'
    break
  } catch { Start-Sleep -Seconds 5 }
}

$pairs = @(
  @(
    @{ name='119_w2_wide_perscale_lr7e-4_ppmi'; preset='gemma4_wide:attn_scale_per_layer=true'; base='gemma4'; parent='118_w1_best_ppmi'; seeds=@(1234,1235); clip=5; lr=0.0007; emb='yes' },
    @{ name='119_w2_perscale_untied_ppmi'; preset='gemma4_wide:attn_scale_per_layer=true,tie_embeddings=false,layer_ffn_hidden=149:149:149:149:194:149:149:149:149:193'; base='gemma4'; parent='118_w1_perscale_untied_budget'; seeds=@(1234,1235); clip=1; lr=0.0003; emb='yes' }
  ),
  @(
    @{ name='119_w2_perscale_kvrank4_ppmi_budget'; preset='gemma4_wide:attn_scale_per_layer=true,shared_kv_rank=4,layer_ffn_hidden=160:160:160:160:319:160:160:160:160:317'; base='gemma4'; parent='118_w1_perscale_kvrank4'; seeds=@(1234,1235); clip=1; lr=0.0003; emb='yes' },
    @{ name='119_w2_perscale_pleshared_ppmi'; preset='gemma4_wide:attn_scale_per_layer=true,ple_shared_table=true'; base='gemma4'; parent='118_w1_best_ppmi'; seeds=@(1234,1235); clip=1; lr=0.0003; emb='yes' }
  ),
  @(
    @{ name='119_w2_perscale_pleinit_ppmi'; preset='gemma4_wide:attn_scale_per_layer=true'; base='gemma4'; parent='118_w1_best_ppmi'; seeds=@(1234,1235); clip=1; lr=0.0003; emb='yes'; ple='yes' },
    @{ name='119_w2_perscale_ple16_ppmi'; preset='gemma4_wide:attn_scale_per_layer=true,ple_dim=16'; base='gemma4'; parent='118_w1_best_ppmi'; seeds=@(1234,1235); clip=1; lr=0.0003; emb='yes' }
  ),
  @(
    @{ name='119_w2_moe_perscale_top4_ppmi'; preset='gemma4_moe:attn_scale_per_layer=true,top_k_experts=4'; base='gemma4'; parent='106_g4moe_combo_ppmi'; seeds=@(1234,1235); clip=1; lr=0.0003; emb='yes' },
    @{ name='119_w2_moe_16e_top4_h11_ppmi'; preset='gemma4_moe:attn_scale_per_layer=true,n_routed_experts=16,top_k_experts=4,moe_ffn_hidden=11'; base='gemma4'; parent='106_g4moe_combo_ppmi'; seeds=@(1234,1235); clip=1; lr=0.0003; emb='yes' }
  )
)

foreach ($pair in $pairs) {
  Log ('PAIR_START ' + (($pair | ForEach-Object { $_.name }) -join ' + '))
  $jobs = @()
  foreach ($spec in $pair) {
    $sb = {
      param($root, $run, $spec, $ppmi)
      Remove-Item Env:LLM_EMB_INIT -ErrorAction SilentlyContinue
      Remove-Item Env:LLM_PLE_INIT -ErrorAction SilentlyContinue
      if ($spec.emb -eq 'yes') { $env:LLM_EMB_INIT = Join-Path $root $ppmi }
      if ($spec.ple -eq 'yes') { $env:LLM_PLE_INIT = Join-Path $root $ppmi }
      & $run -Experiment $spec.name -Preset $spec.preset -Base $spec.base -Parent $spec.parent -Seeds $spec.seeds -Steps 2000 -GradClip $spec.clip -Lr $spec.lr -WarmupSteps 101 -WeightDecay 0.1 -EvalBatches 8 *> (Join-Path $root ("results\tessera_progress\119_gemma4_wave2\out_" + $spec.name + ".log"))
      exit $LASTEXITCODE
    }
    $jobs += Start-Job -ScriptBlock $sb -ArgumentList $root, $run, $spec, $ppmi
  }
  $jobs | Wait-Job | Out-Null
  foreach ($j in $jobs) {
    $state = $j.State
    $reason = $j.ChildJobs[0].JobStateInfo.Reason
    Log ("JOB_END state=$state reason=$reason")
    Remove-Job $j -Force
  }
  Log ('PAIR_DONE ' + (($pair | ForEach-Object { $_.name }) -join ' + '))
}
Log 'QUEUE_DONE'
