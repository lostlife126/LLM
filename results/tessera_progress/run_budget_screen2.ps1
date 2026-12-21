$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$seeds = @(1234, 1235)
$stages = @(
  @{ Exp = '23_budget_wd005_wide_hd64'; Parent = '18_budget_lr5e4_wide_hd64'; GradClip = 5.0; Lr = 0.0005; WeightDecay = 0.05 },
  @{ Exp = '24_budget_wd02_wide_hd64'; Parent = '18_budget_lr5e4_wide_hd64'; GradClip = 5.0; Lr = 0.0005; WeightDecay = 0.2 },
  @{ Exp = '25_budget_lr6e4_wide_hd64'; Parent = '18_budget_lr5e4_wide_hd64'; GradClip = 5.0; Lr = 0.0006 },
  @{ Exp = '26_budget_lr7e4_wide_hd64'; Parent = '25_budget_lr6e4_wide_hd64'; GradClip = 5.0; Lr = 0.0007 }
)
foreach ($s in $stages) {
  $args = @{
    Experiment = $s.Exp
    Preset = 'tessera_wide_hd64'
    Base = 'tessera_wide_hd64'
    Parent = $s.Parent
    Seeds = $seeds
    GradClip = $s.GradClip
    Lr = $s.Lr
  }
  if ($s.ContainsKey('WeightDecay')) { $args['WeightDecay'] = $s.WeightDecay }
  & (Join-Path $root 'run_stage.ps1') @args
  if ($LASTEXITCODE -ne 0) {
    throw ("stage {0} failed with exit {1}" -f $s.Exp, $LASTEXITCODE)
  }
}
