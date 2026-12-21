$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$seeds = @(1234, 1235)
$stages = @(
  @{ Exp = '35_lowrank_emb_r64_4l'; Preset = 'tessera_4l_wide_hd64:embedding_rank=64,ffn_hidden=694' },
  @{ Exp = '36_lowrank_emb_r32_4l'; Preset = 'tessera_4l_wide_hd64:embedding_rank=32,ffn_hidden=718' }
)
foreach ($s in $stages) {
  & (Join-Path $root 'run_stage.ps1') -Experiment $s.Exp -Preset $s.Preset `
    -Base 'tessera_4l_wide_hd64' -Parent '28_budget_4l_wide_hd64' `
    -Seeds $seeds -GradClip 5.0 -Lr 0.0007
  if ($LASTEXITCODE -ne 0) {
    throw ("stage {0} failed with exit {1}" -f $s.Exp, $LASTEXITCODE)
  }
}
