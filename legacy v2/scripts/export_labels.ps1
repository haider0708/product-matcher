param(
    [string]$Root = ".",
    [string]$PythonExe = "python",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$argsList = @(
    "-m", "product_matcher.cli",
    "export-labels",
    "--root", $Root
)

Write-Host "==> Export manual labels"
Write-Host "$PythonExe $($argsList -join ' ')"
if (-not $DryRun) {
    & $PythonExe @argsList
}
