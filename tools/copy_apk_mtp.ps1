$ErrorActionPreference = 'Stop'
$apk = "$env:USERPROFILE\Downloads\PrivateLM.apk"
if (-not (Test-Path $apk)) {
  Copy-Item "D:\cross-platform-llm-client-main\build\app\outputs\flutter-apk\app-release.apk" $apk -Force
}

$shell = New-Object -ComObject Shell.Application
$computer = $shell.NameSpace(17)
$phoneItem = $null
foreach ($item in $computer.Items()) {
  if ($item.Name -eq 'Galaxy S23') { $phoneItem = $item; break }
}
if (-not $phoneItem) { throw 'Galaxy S23 not found in This PC' }

$internal = $null
foreach ($item in $phoneItem.GetFolder.Items()) {
  if ($item.Name -match 'Internal|Phone|Внутренн') { $internal = $item; break }
}
if (-not $internal) { $internal = @($phoneItem.GetFolder.Items())[0] }
Write-Output "storage=$($internal.Name)"

$download = $null
foreach ($item in $internal.GetFolder.Items()) {
  if ($item.Name -match '^(Download|Downloads|Загрузки)$') { $download = $item; break }
}
if (-not $download) { throw 'Download folder not found on phone' }
Write-Output "dest=$($download.Name)"

$dest = $download.GetFolder
foreach ($item in @($dest.Items())) {
  if ($item.Name -eq 'PrivateLM.apk' -or $item.Name -eq 'app-release.apk') {
    Write-Output "removing old $($item.Name)"
    $item.InvokeVerb('delete')
  }
}
Start-Sleep -Seconds 1

Write-Output "Copying PrivateLM.apk ($((Get-Item $apk).Length) bytes)..."
$dest.CopyHere($apk, 20)

$deadline = (Get-Date).AddMinutes(5)
$found = $false
while ((Get-Date) -lt $deadline) {
  Start-Sleep -Seconds 3
  foreach ($item in @($dest.Items())) {
    if ($item.Name -eq 'PrivateLM.apk') {
      $sz = $null
      try { $sz = $item.ExtendedProperty('System.Size') } catch {}
      Write-Output "COPIED name=$($item.Name) size=$sz"
      $found = $true
      break
    }
  }
  if ($found) { break }
  Write-Output 'waiting...'
}
if (-not $found) { throw 'COPY NOT CONFIRMED' }
Write-Output 'DONE'
