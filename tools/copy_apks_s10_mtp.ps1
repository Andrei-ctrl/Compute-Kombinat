#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
$PhoneName = 'Galaxy S10'
$Apks = @(
  @{ Path = "$env:USERPROFILE\Downloads\PrivateLM.apk"; Dest = 'PrivateLM.apk' },
  @{ Path = "$env:USERPROFILE\Downloads\tailscale-android-universal.apk"; Dest = 'Tailscale.apk' }
)

function Get-PhoneDownloadFolder([string]$Name) {
  $shell = New-Object -ComObject Shell.Application
  $computer = $shell.NameSpace(17)
  $phoneItem = $null
  foreach ($item in $computer.Items()) {
    if ($item.Name -eq $Name) { $phoneItem = $item; break }
  }
  if (-not $phoneItem) { throw "$Name not found in This PC" }

  $internal = $null
  foreach ($item in $phoneItem.GetFolder.Items()) {
    if ($item.Name -match 'Internal|Phone|Внутренн|Speicher') { $internal = $item; break }
  }
  if (-not $internal) { $internal = @($phoneItem.GetFolder.Items())[0] }
  Write-Host "storage=$($internal.Name)"

  $download = $null
  foreach ($item in $internal.GetFolder.Items()) {
    if ($item.Name -match '^(Download|Downloads|Загрузки)$') { $download = $item; break }
  }
  if (-not $download) { throw 'Download folder not found on phone' }
  Write-Host "dest=$($download.Name)"
  return $download.GetFolder
}

function Copy-ToMtp($destFolder, [string]$srcPath, [string]$destName) {
  if (-not (Test-Path $srcPath)) { throw "Missing APK: $srcPath" }
  foreach ($item in @($destFolder.Items())) {
    if ($item.Name -eq $destName) {
      Write-Host "removing old $destName"
      $item.InvokeVerb('delete')
    }
  }
  Start-Sleep -Seconds 1
  $tmp = Join-Path $env:TEMP $destName
  Copy-Item $srcPath $tmp -Force
  Write-Host "Copying $destName ($((Get-Item $tmp).Length) bytes)..."
  $destFolder.CopyHere($tmp, 20)
  $deadline = (Get-Date).AddMinutes(10)
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 3
    foreach ($item in @($destFolder.Items())) {
      if ($item.Name -eq $destName) {
        $sz = $null
        try { $sz = $item.ExtendedProperty('System.Size') } catch {}
        Write-Host "COPIED name=$($item.Name) size=$sz"
        return
      }
    }
    Write-Host 'waiting...'
  }
  throw "COPY NOT CONFIRMED for $destName"
}

$dest = Get-PhoneDownloadFolder $PhoneName
foreach ($a in $Apks) {
  Copy-ToMtp $dest $a.Path $a.Dest
}
Write-Host 'DONE — both APKs on phone Download folder'
