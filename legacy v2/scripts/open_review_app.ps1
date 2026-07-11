param(
    [string]$Root = ".",
    [string]$PythonExe = "python",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 8765,
    [switch]$NoOpen,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$argsList = @(
    "-m", "product_matcher.cli",
    "review",
    "--root", $Root,
    "--host", $HostName,
    "--port", "$Port"
)

if ($NoOpen) {
    $argsList += "--no-open"
}

Write-Host "==> Open product review app"
Write-Host "$PythonExe $($argsList -join ' ')"
if (-not $DryRun) {
    & $PythonExe @argsList
}
