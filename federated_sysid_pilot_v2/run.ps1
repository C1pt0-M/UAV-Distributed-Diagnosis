$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($stage in @('simulate.py','fit.py','analyse.py','figures.py','verify.py')) {
        & python -B -u $stage
        if ($LASTEXITCODE -ne 0) { throw "$stage failed with exit code $LASTEXITCODE" }
    }
} finally {
    Pop-Location
}
