$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$seeds = @(1234, 1235, 1236, 1237, 1238)
$stages = @(
  @{ Exp = '19_deepseek_mla'; Preset = 'deepseek_mla'; Base = 'deepseek_mla'; Parent = '12_wide_long_hd64' },
  @{ Exp = '20_deepseek_v2'; Preset = 'deepseek_v2'; Base = 'deepseek_v2'; Parent = '19_deepseek_mla' },
  @{ Exp = '21_deepseek_v3'; Preset = 'deepseek_v3'; Base = 'deepseek_v3'; Parent = '20_deepseek_v2' },
  @{ Exp = '22_mistral_dense'; Preset = 'mistral_dense'; Base = 'mistral_dense'; Parent = '12_wide_long_hd64' }
)
foreach ($s in $stages) {
  & (Join-Path $root 'run_stage.ps1') -Experiment $s.Exp -Preset $s.Preset -Base $s.Base -Parent $s.Parent -Seeds $seeds
  if ($LASTEXITCODE -ne 0) {
    throw ("stage {0} failed with exit {1}" -f $s.Exp, $LASTEXITCODE)
  }
}
