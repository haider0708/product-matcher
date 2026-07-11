# Product Matcher v3 - full 58-shop run
param(
    [string]$Shops = "",
    [int]$Limit = 0,
    [switch]$NoAI,
    [switch]$Fresh
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\Activate.ps1

$args_list = @("run")
if ($Shops) { $args_list += @("--shops", $Shops) }
if ($Limit -gt 0) { $args_list += @("--limit", $Limit) }
if ($NoAI) { $args_list += "--no-ai" }
if ($Fresh) { $args_list += "--fresh" }

matcher @args_list
