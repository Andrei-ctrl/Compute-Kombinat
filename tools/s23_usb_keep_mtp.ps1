#Requires -Version 5.1
<#
.SYNOPSIS
  Keep Galaxy S23 USB in file-transfer (MTP) mode whenever ADB is online.

.DESCRIPTION
  Samsung resets persist.sys.usb.config to sec_charging,adb. Without root that
  cannot be changed. This script re-applies:
    svc usb setFunctions mtp
    svc usb setScreenUnlockedFunctions mtp
    svc usb enableUsbDataSignal true
  every time the phone is connected (poll loop or scheduled task).
#>
[CmdletBinding()]
param(
  [switch]$RegisterTask,
  [switch]$UnregisterTask,
  [switch]$Once,
  [int]$IntervalSec = 20
)

$ErrorActionPreference = 'Continue'
$TaskName = 'S23UsbKeepMtp'
$Adb = "$env:LOCALAPPDATA\Android\platform-tools\adb.exe"
if (-not (Test-Path $Adb)) {
  $cmd = Get-Command adb -ErrorAction SilentlyContinue
  if ($cmd) { $Adb = $cmd.Source } else { throw 'adb.exe not found' }
}

function Test-Device {
  $lines = @(& $Adb devices 2>$null | Where-Object { $_ -match "`tdevice$" })
  return $lines.Count -gt 0
}

function Set-Mtp {
  $null = & $Adb shell settings put global adb_enabled 1 2>$null
  $null = & $Adb shell svc usb setFunctions mtp 2>$null
  $null = & $Adb shell svc usb setScreenUnlockedFunctions mtp 2>$null
  $null = & $Adb shell svc usb enableUsbDataSignal true 2>$null
}

if ($UnregisterTask) {
  $null = schtasks /Delete /TN $TaskName /F 2>$null
  Write-Host "Removed $TaskName"
  return
}

if ($RegisterTask) {
  Write-Host 'Windows USB task disabled — use on-phone daemon:'
  Write-Host '  sh /data/local/tmp/s23_cluster_daemon.sh'
  $null = schtasks /Delete /TN $TaskName /F 2>$null
  $null = schtasks /Delete /TN 'S23ClusterLockdown' /F 2>$null
  return
}

if ($Once) {
  if (Test-Device) { Set-Mtp }
  exit 0
}

Write-Host "Watching USB/ADB — forcing MTP every ${IntervalSec}s. Ctrl+C to stop."
$wasOnline = $false
while ($true) {
  $online = Test-Device
  if ($online) {
    Set-Mtp
    if (-not $wasOnline) {
      $fn = (& $Adb shell svc usb getFunctions 2>$null | Out-String).Trim()
      Write-Host "$(Get-Date -Format 'HH:mm:ss') device online, usb=$fn"
    }
  } elseif ($wasOnline) {
    Write-Host "$(Get-Date -Format 'HH:mm:ss') device offline"
  }
  $wasOnline = $online
  Start-Sleep -Seconds $IntervalSec
}
