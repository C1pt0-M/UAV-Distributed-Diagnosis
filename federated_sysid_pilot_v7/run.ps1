param([string]$Python = "python")
$ErrorActionPreference = "Stop"
foreach ($stage in "simulate.py","candidates.py","decide.py","evaluate.py","supplement.py","personal_control.py","uncertainty.py","figures.py") {
    & $Python -B (Join-Path $PSScriptRoot $stage)
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
