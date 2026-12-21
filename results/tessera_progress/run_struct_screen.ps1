$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$seeds = @(1234, 1235)
$stages = @(
  @{ Exp = '29_gqa4_wide_hd64'; Preset = 'tessera_wide_hd64:n_kv_heads=4,ffn_hidden=267'; Base = 'tessera_wide_hd64' },
  @{ Exp = '28_budget_8l_wide_hd64'; Preset = 'tessera_8l_wide_hd64'; Base = 'tessera_wide_hd64' },
  @{ Exp = '28_budget_4l_wide_hd64'; Preset = 'tessera_4l_wide_hd64'; Base = 'tessera_wide_hd64' },
  @{ Exp = '30_budget_wide_shared'; Preset = 'tessera_wide_shared'; Base = 'tessera_wide_hd64' },
  @{ Exp = '31_budget_wide_hybrid'; Preset = 'tessera_wide_hybrid'; Base = 'tessera_wide_hd64' }
)
foreach ($s in $stages) {
  & (Join-Path $root 'run_stage.ps1') -Experiment $s.Exp -Preset $s.Preset -Base $s.Base `
    -Parent '26_budget_lr7e4_wide_hd64' -Seeds $seeds -GradClip 5.0 -Lr 0.0007
  if ($LASTEXITCODE -ne 0) {
    throw ("stage {0} failed with exit {1}" -f $s.Exp, $LASTEXITCODE)
  }
}
