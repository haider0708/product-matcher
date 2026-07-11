param(
    [string]$InputRoot = "ALL DATA\merged_data_new\retail",
    [string]$OutputRoot = ".",
    [string]$PythonExe = "python",
    [switch]$FullRefresh,
    [switch]$DryRun
)

$script = Join-Path $PSScriptRoot "run_full_retail_pipeline.ps1"
$argsList = @(
    "-InputRoot", $InputRoot,
    "-OutputRoot", $OutputRoot,
    "-PythonExe", $PythonExe
)
if ($FullRefresh) { $argsList += "-FullRefresh" }
if ($DryRun) { $argsList += "-DryRun" }

& $script @argsList
