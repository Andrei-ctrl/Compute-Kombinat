#Requires -Version 5.1
<#
.SYNOPSIS
  Apply / heal Galaxy S23 cluster-node lockdown (disabled bloat + worker settings).

.DESCRIPTION
  Reads tools/s23_cluster_lockdown.json and forces:
    - pm disable-user for every listed package (survives reboot; re-heals if OTA flips)
    - settings put for RAM Plus / power / rampart / wifi
    - deviceidle whitelist + battery unrestricted for PrivateLM & Tailscale
    - stay-awake while USB/power connected (runtime)

  Native Android state (disable-user, settings, whitelist, Unrestricted) already
  survives reboot. This script is the heal path after OTA / Device Care / reboot
  when the phone is reachable over ADB.

.EXAMPLE
  .\tools\s23_cluster_lockdown.ps1
  .\tools\s23_cluster_lockdown.ps1 -RegisterTask   # auto-heal when phone is on USB
  .\tools\s23_cluster_lockdown.ps1 -VerifyOnly
#>
[CmdletBinding()]
param(
  [switch]$RegisterTask,
  [switch]$UnregisterTask,
  [switch]$VerifyOnly,
  [switch]$Quiet
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $PSScriptRoot 's23_cluster_lockdown.json'))) {
  $Root = $PSScriptRoot
}
$JsonPath = Join-Path $PSScriptRoot 's23_cluster_lockdown.json'
$TaskName = 'S23ClusterLockdown'
$AdbCandidates = @(
  "$env:LOCALAPPDATA\Android\platform-tools\adb.exe",
  "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
  "$env:ANDROID_HOME\platform-tools\adb.exe",
  'adb'
)

function Write-Log([string]$Message) {
  if (-not $Quiet) { Write-Host $Message }
}

function Get-Adb {
  foreach ($c in $AdbCandidates) {
    if ($c -eq 'adb') {
      $cmd = Get-Command adb -ErrorAction SilentlyContinue
      if ($cmd) { return $cmd.Source }
    } elseif (Test-Path $c) { return $c }
  }
  throw 'adb.exe not found. Install platform-tools or add adb to PATH.'
}

function Invoke-Adb([string[]]$AdbArgs) {
  # Call as: Invoke-Adb @('shell','pm','list','packages','-d')
  # (splat array — do NOT pass bare -d, PowerShell would eat it as a switch)
  & $script:Adb @AdbArgs 2>$null | ForEach-Object { "$_" }
}

function Test-Device {
  $lines = @(Invoke-Adb @('devices') | Where-Object { $_ -match "`tdevice$" })
  return $lines.Count -gt 0
}

function Get-Snapshot {
  if (-not (Test-Path $JsonPath)) { throw "Missing snapshot: $JsonPath" }
  Get-Content -Raw -Path $JsonPath | ConvertFrom-Json
}

function Get-DisabledPackages {
  @(Invoke-Adb @('shell', 'pm', 'list', 'packages', '-d')) |
    ForEach-Object { $_.Trim() } |
    Where-Object { $_ -match '^package:' } |
    ForEach-Object { ($_ -replace '^package:', '').Trim() } |
    Where-Object { $_ }
}

function Apply-Lockdown([object]$snap) {
  $disabledNow = Get-DisabledPackages
  $reDisabled = 0
  foreach ($pkg in @($snap.disabledPackages)) {
    if (-not $pkg) { continue }
    if ($disabledNow -contains $pkg) { continue }
    $null = Invoke-Adb @('shell', 'pm', 'disable-user', '--user', '0', $pkg)
    $reDisabled++
    Write-Log "  disable-user $pkg"
  }

  foreach ($prop in $snap.settings.PSObject.Properties) {
    $full = $prop.Name
    $val = [string]$prop.Value
    $dot = $full.IndexOf('.')
    if ($dot -lt 1) { continue }
    $ns = $full.Substring(0, $dot)
    $key = $full.Substring($dot + 1)
    $null = Invoke-Adb @('shell', 'settings', 'put', $ns, $key, $val)
  }

  foreach ($pkg in @($snap.deviceIdleWhitelist)) {
    $null = Invoke-Adb @('shell', 'dumpsys', 'deviceidle', 'whitelist', "+$pkg")
    $null = Invoke-Adb @('shell', 'cmd', 'deviceidle', 'whitelist', "+$pkg")
  }

  foreach ($pkg in @($snap.batteryUnrestricted)) {
    $null = Invoke-Adb @('shell', 'cmd', 'appops', 'set', $pkg, 'RUN_ANY_IN_BACKGROUND', 'allow')
    $null = Invoke-Adb @('shell', 'cmd', 'appops', 'set', $pkg, 'WAKE_LOCK', 'allow')
    # Keep unused-app auto-manage off
    $null = Invoke-Adb @('shell', 'cmd', 'appops', 'set', $pkg, 'AUTO_REVOKE_PERMISSIONS_IF_UNUSED', 'ignore')
  }

  # Runtime (does not survive reboot by itself; healed whenever this script runs)
  $null = Invoke-Adb @('shell', 'svc', 'power', 'stayon', 'true')
  $null = Invoke-Adb @('shell', 'cmd', 'power', 'set-adaptive-power-saver-enabled', 'false')
  $null = Invoke-Adb @('shell', 'cmd', 'power', 'set-mode', '0')

  # USB: Samsung persist default is sec_charging,adb (root required to change).
  # Keep data mode via current functions + screen-unlocked functions = MTP.
  $usbFn = 'mtp'
  if ($snap.usb -and $snap.usb.functions) { $usbFn = [string]$snap.usb.functions }
  $null = Invoke-Adb @('shell', 'settings', 'put', 'global', 'adb_enabled', '1')
  $null = Invoke-Adb @('shell', 'svc', 'usb', 'setFunctions', $usbFn)
  $null = Invoke-Adb @('shell', 'svc', 'usb', 'setScreenUnlockedFunctions', $usbFn)
  $null = Invoke-Adb @('shell', 'svc', 'usb', 'enableUsbDataSignal', 'true')

  return $reDisabled
}

function Test-Lockdown([object]$snap) {
  $disabledNow = Get-DisabledPackages
  $missing = @($snap.disabledPackages | Where-Object { $_ -and ($disabledNow -notcontains $_) })
  $badSettings = @()
  foreach ($prop in $snap.settings.PSObject.Properties) {
    $full = $prop.Name
    $want = [string]$prop.Value
    $dot = $full.IndexOf('.')
    $ns = $full.Substring(0, $dot)
    $key = $full.Substring($dot + 1)
    $got = ([string](Invoke-Adb @('shell', 'settings', 'get', $ns, $key))).Trim()
    if ($got -ne $want) { $badSettings += "$full want=$want got=$got" }
  }
  $wl = [string](Invoke-Adb @('shell', 'dumpsys', 'deviceidle', 'whitelist'))
  $missingWl = @($snap.deviceIdleWhitelist | Where-Object { $wl -notmatch [regex]::Escape($_) })

  [pscustomobject]@{
    Ok            = ($missing.Count -eq 0 -and $badSettings.Count -eq 0 -and $missingWl.Count -eq 0)
    MissingPkgs   = $missing
    BadSettings   = $badSettings
    MissingWhitelist = $missingWl
    DisabledCount = $disabledNow.Count
  }
}

# --- task registration ---
if ($UnregisterTask) {
  $null = schtasks /Delete /TN $TaskName /F 2>$null
  Write-Log "Removed scheduled task '$TaskName'."
  return
}

if ($RegisterTask) {
  Write-Log 'Windows scheduled tasks are disabled. Lockdown runs on the phone:'
  Write-Log '  sh /data/local/tmp/s23_cluster_daemon.sh'
  Write-Log '  + PrivateLM ClusterLockdownService (on boot).'
  $null = schtasks /Delete /TN $TaskName /F 2>$null
  $null = schtasks /Delete /TN 'S23UsbKeepMtp' /F 2>$null
  return
}

$script:Adb = Get-Adb
if (-not (Test-Device)) {
  if ($Quiet) { exit 0 }
  Write-Log 'No ADB device online — skip (will retry when phone is connected).'
  exit 0
}

$snap = Get-Snapshot

if ($VerifyOnly) {
  $v = Test-Lockdown $snap
  Write-Log ("Verify: ok={0} disabled={1} missing_pkgs={2} bad_settings={3} missing_wl={4}" -f `
    $v.Ok, $v.DisabledCount, $v.MissingPkgs.Count, $v.BadSettings.Count, $v.MissingWhitelist.Count)
  if ($v.MissingPkgs) { $v.MissingPkgs | ForEach-Object { Write-Log "  PKG $_" } }
  if ($v.BadSettings) { $v.BadSettings | ForEach-Object { Write-Log "  SET $_" } }
  if ($v.MissingWhitelist) { $v.MissingWhitelist | ForEach-Object { Write-Log "  WL $_" } }
  if (-not $v.Ok) { exit 2 }
  exit 0
}

Write-Log 'Applying S23 cluster lockdown…'
$n = Apply-Lockdown $snap
$v = Test-Lockdown $snap
Write-Log ("Done. re-disabled={0} total_disabled={1} verify_ok={2}" -f $n, $v.DisabledCount, $v.Ok)
if (-not $v.Ok) {
  if ($v.MissingPkgs) { $v.MissingPkgs | ForEach-Object { Write-Log "  still enabled: $_" } }
  if ($v.BadSettings) { $v.BadSettings | ForEach-Object { Write-Log "  $_" } }
  exit 2
}
