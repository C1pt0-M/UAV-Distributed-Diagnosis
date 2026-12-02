param([string]$Python = "python")
$ErrorActionPreference = "Stop"
foreach ($stage in "simulate.py","fit.py","value.py","assess.py","checks.py","figures.py") {
    & $Python -B (Join-Path $PSScriptRoot $stage)
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
