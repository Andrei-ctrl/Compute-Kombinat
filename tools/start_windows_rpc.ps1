#Requires -Version 5.1
<##
.SYNOPSIS
  Start the Windows llama.cpp RPC worker used by the Linux dashboard.

This intentionally starts only ggml-rpc-server. The dashboard and coordinator
remain server-owned, so a Windows login cannot accidentally create a second
dashboard or a competing model process.
#>
[CmdletBinding()]
param(
  [int] $Port = 50052,
  [string] $BindHost = '0.0.0.0',
  [switch] $StopExisting
)

$ErrorActionPreference = 'Stop'
$dirs = @(
  "$env:USERPROFILE\llama-b13501-win-cuda",
  "$env:USERPROFILE\llama-b11200-win-cuda",
  "$env:USERPROFILE\llama-b11200-win-vulkan",
  "$env:USERPROFILE\llama-b11200-win"
)
$binDir = $dirs | Where-Object { Test-Path (Join-Path $_ 'ggml-rpc-server.exe') } | Select-Object -First 1
if (-not $binDir) {
  throw 'No compatible ggml-rpc-server.exe was found in the configured llama.cpp directories.'
}
$rpcExe = Join-Path $binDir 'ggml-rpc-server.exe'

$existing = @(Get-CimInstance Win32_Process -Filter "Name='ggml-rpc-server.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.CommandLine -match "(?:^|\s)-p\s+$Port(?:\s|$)" })
if ($existing -and -not $StopExisting) {
  Write-Host "Windows RPC :$Port is already running (PID $($existing[0].ProcessId))."
  exit 0
}
if ($existing) {
  $existing | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Start-Sleep -Milliseconds 500
}

$deviceCsv = if ($binDir -match 'cuda') { 'CUDA0,CPU' } elseif ($binDir -match 'vulkan') { 'Vulkan0,CPU' } else { 'CPU' }
$args = @('-H', $BindHost, '-p', "$Port", '-t', '4', '-c', '-d', $deviceCsv)
Start-Process -FilePath $rpcExe -ArgumentList $args -WorkingDirectory $binDir -WindowStyle Hidden | Out-Null

$deadline = (Get-Date).AddSeconds(8)
do {
  Start-Sleep -Milliseconds 250
  $tcp = Test-NetConnection -ComputerName '127.0.0.1' -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue
} while (-not $tcp -and (Get-Date) -lt $deadline)
if (-not $tcp) {
  throw "Windows RPC did not accept connections on 127.0.0.1:$Port."
}
Write-Host "Windows RPC :$Port is ready ($deviceCsv) using $binDir (bind $BindHost)"
