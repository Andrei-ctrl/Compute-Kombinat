$ErrorActionPreference = 'Continue'
$adb = "$env:LOCALAPPDATA\Android\platform-tools\adb.exe"
$ui = "$env:TEMP\s23_ui.xml"

function Adb { & $adb @args }

function Dump-Ui {
  Adb shell uiautomator dump /sdcard/uidump.xml | Out-Null
  Adb pull /sdcard/uidump.xml $ui 2>$null | Out-Null
}

function Get-Texts {
  Dump-Ui
  [regex]::Matches((Get-Content -Raw $ui), 'text="([^"]+)"') |
    ForEach-Object { $_.Groups[1].Value } |
    Where-Object { $_ }
}

function Tap-Text([string]$needle) {
  Dump-Ui
  $raw = Get-Content -Raw $ui
  $rx = [regex]::new(('text="[^"]*{0}[^"]*"[^>]*bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"' -f [regex]::Escape($needle)), 'IgnoreCase')
  $m = $rx.Match($raw)
  if (-not $m.Success) {
    $rx = [regex]::new(('bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"[^>]*text="[^"]*{0}[^"]*"' -f [regex]::Escape($needle)), 'IgnoreCase')
    $m = $rx.Match($raw)
  }
  if (-not $m.Success) { return $false }
  $x = [int](([int]$m.Groups[1].Value + [int]$m.Groups[3].Value) / 2)
  $y = [int](([int]$m.Groups[2].Value + [int]$m.Groups[4].Value) / 2)
  Write-Host "TAP '$needle' -> $x,$y"
  Adb shell input tap $x $y
  Start-Sleep -Seconds 1
  return $true
}

function Tap-CheckedSwitch {
  Dump-Ui
  $raw = Get-Content -Raw $ui
  $m = [regex]::Match($raw, 'checked="true"[^>]*bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"')
  if (-not $m.Success) {
    $m = [regex]::Match($raw, 'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"[^>]*checked="true"')
  }
  if (-not $m.Success) { return $false }
  $x = [int](([int]$m.Groups[1].Value + [int]$m.Groups[3].Value) / 2)
  $y = [int](([int]$m.Groups[2].Value + [int]$m.Groups[4].Value) / 2)
  Write-Host "TAP checked switch -> $x,$y"
  Adb shell input tap $x $y
  Start-Sleep -Seconds 1
  return $true
}

Write-Host '=== RAM Plus ==='
Adb shell settings get global ram_expand_size
Adb shell settings put global ram_expand_size 0
Adb shell settings get global ram_expand_size

Write-Host '=== PrivateLM app info / battery ==='
Adb shell am start -a android.settings.APPLICATION_DETAILS_SETTINGS -d package:com.orailnoor.privatelm | Out-Null
Start-Sleep -Seconds 2
Get-Texts | Select-Object -First 25
[void](Tap-Text 'Battery')
Start-Sleep -Seconds 1
Write-Host '--- battery page ---'
Get-Texts
foreach ($t in @('Unrestricted', 'No restrictions', 'Allow background usage', 'Optimize battery usage', 'App power management', 'Background usage limits')) {
  if (Tap-Text $t) {
    Start-Sleep -Seconds 1
    Get-Texts | Select-Object -First 25
    [void](Tap-Text 'Unrestricted')
    [void](Tap-Text 'Allow')
  }
}

Write-Host '=== Disable manage-if-unused PrivateLM ==='
Adb shell am start -a android.settings.APPLICATION_DETAILS_SETTINGS -d package:com.orailnoor.privatelm | Out-Null
Start-Sleep -Seconds 1
if (Tap-Text 'Manage app if unused') {
  Get-Texts
  [void](Tap-CheckedSwitch)
}

Write-Host '=== Tailscale battery ==='
Adb shell am start -a android.settings.APPLICATION_DETAILS_SETTINGS -d package:com.tailscale.ipn | Out-Null
Start-Sleep -Seconds 1
[void](Tap-Text 'Battery')
Start-Sleep -Seconds 1
Get-Texts
foreach ($t in @('Unrestricted', 'No restrictions', 'Optimize battery usage', 'Background usage limits')) {
  if (Tap-Text $t) {
    Start-Sleep -Seconds 1
    Get-Texts | Select-Object -First 20
    [void](Tap-Text 'Unrestricted')
    [void](Tap-Text 'Allow')
  }
}

Write-Host '=== Tailscale manage-if-unused ==='
Adb shell am start -a android.settings.APPLICATION_DETAILS_SETTINGS -d package:com.tailscale.ipn | Out-Null
Start-Sleep -Seconds 1
if (Tap-Text 'Manage app if unused') {
  [void](Tap-CheckedSwitch)
}

Write-Host '=== Bring PrivateLM foreground + stay on ==='
Adb shell monkey -p com.orailnoor.privatelm -c android.intent.category.LAUNCHER 1 | Out-Null
Start-Sleep -Seconds 2
Adb shell svc power stayon true
Adb shell cmd power set-fixed-performance-mode-enabled true
Adb shell cmd power set-adaptive-power-saver-enabled false
Adb shell cmd power set-mode 0

Write-Host '=== FINAL STATUS ==='
Adb shell dumpsys deviceidle whitelist | Select-String 'privatelm|tailscale'
Adb shell settings get global ram_expand_size
Adb shell settings get global restricted_device_performance
Adb shell settings get global stay_on_while_plugged_in
Adb shell settings get global wifi_power_save
Adb shell settings get global low_power
Adb shell cat /proc/meminfo | Select-String 'MemTotal|MemAvailable|SwapTotal|SwapFree'
Adb shell sh -c 'echo main=$(cat /proc/$(pidof com.orailnoor.privatelm)/cpuset); echo cluster=$(cat /proc/$(pidof com.orailnoor.privatelm:cluster)/cpuset); echo ts=$(cat /proc/$(pidof com.tailscale.ipn)/cpuset)'
Adb shell dumpsys wifi | Select-String 'WifiLock\{PrivateLM'
Write-Host 'DONE'
