param([string]$Python = "python")
$ErrorActionPreference = "Stop"
foreach ($stage in "simulate.py","fit.py","evaluate.py","operating_points.py","figures.py","verify.py") {
    & $Python -B (Join-Path $PSScriptRoot $stage)
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
