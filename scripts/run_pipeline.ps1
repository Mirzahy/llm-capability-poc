param([switch]$PrepareData, [switch]$SkipNeural)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$taskPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
if ($PrepareData) {
    foreach ($phase in @('download', 'inspect', 'preprocess')) {
        & $taskPython -m capability_poc.cli $phase
        if ($LASTEXITCODE -ne 0) { throw "Phase $phase failed" }
    }
}
& $taskPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
if ($SkipNeural) { & $taskPython -m capability_poc.cli run --skip-neural }
else { & $taskPython -m capability_poc.cli run }
if ($LASTEXITCODE -ne 0) { throw 'Pipeline failed; see results/failure_run.json' }
