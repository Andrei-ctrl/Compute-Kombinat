#Requires -Version 5.1
<#
.SYNOPSIS
  Ensure the local GGUF model directory exists (default D:\models).
#>
$ErrorActionPreference = 'Stop'
$ModelsDir = if ($env:MODELS_DIR) { $env:MODELS_DIR } else { 'D:\models' }
if (-not (Test-Path -LiteralPath $ModelsDir)) {
  New-Item -ItemType Directory -Path $ModelsDir -Force | Out-Null
  Write-Host "Created $ModelsDir"
} else {
  Write-Host "OK: $ModelsDir"
}