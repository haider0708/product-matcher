param(
    [string]$PythonExe = "python",
    [string]$EmbeddingModel = "intfloat/multilingual-e5-small",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$EmbeddingDevice = "auto",
    [switch]$DryRun
)

$script = Join-Path $PSScriptRoot "setup_pipeline.ps1"
$argsList = @(
    "-PythonExe", $PythonExe,
    "-EmbeddingModel", $EmbeddingModel,
    "-EmbeddingDevice", $EmbeddingDevice
)
if ($DryRun) { $argsList += "-DryRun" }

& $script @argsList
