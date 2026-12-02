$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($step in @('simulate.py','train.py','evaluate.py','figures.py','verify.py')) {
        python -B -u $step
        if ($LASTEXITCODE -ne 0) {throw "$step failed"}
    }
} finally {Pop-Location}
