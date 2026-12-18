#Requires -Version 5.1
<##
.SYNOPSIS
  Configure a narrow inbound firewall policy for the llama.cpp RPC worker.

.DESCRIPTION
  llama.cpp RPC has no application-level authentication.  This script creates
  explicit TCP/50052 rules restricted to the trusted home LAN and Tailscale
  CIDRs, and removes only the legacy broad rules created by the older helper.
  It must be run from an elevated PowerShell prompt.  Use -WhatIf first.
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
  [int] $Port = 50052,
  [Parameter(Mandatory = $true)][string[]] $LanNetworks,
  [string[]] $TailscaleNetworks = @('100.64.0.0/10'),
  [switch] $KeepLegacyRules
)

$ErrorActionPreference = 'Stop'
$rulePrefix = 'Compute Kombinat RPC'
$legacyRules = @(
  'ggml-rpc-cuda',
  'ggml-rpc-vulkan',
  'ggml-rpc-server'
)

function Add-RpcRule {
  param(
    [Parameter(Mandatory = $true)][string] $Name,
    [Parameter(Mandatory = $true)][string[]] $RemoteAddress
  )
  $params = @{
    DisplayName = $Name
    Direction = 'Inbound'
    Action = 'Allow'
    Protocol = 'TCP'
    LocalPort = "$Port"
    RemoteAddress = $RemoteAddress
    Profile = 'Private'
    EdgeTraversalPolicy = 'Block'
  }
  if ($PSCmdlet.ShouldProcess($Name, "allow TCP/$Port from $($RemoteAddress -join ',')")) {
    New-NetFirewallRule @params | Out-Null
  }
}

if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)) {
  throw 'Run this script from an elevated PowerShell prompt.'
}

if (-not $KeepLegacyRules) {
  foreach ($name in $legacyRules) {
    if ($PSCmdlet.ShouldProcess($name, 'remove legacy broad RPC firewall rule')) {
      Remove-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue
    }
  }
}

Add-RpcRule -Name "$rulePrefix LAN TCP $Port" -RemoteAddress $LanNetworks
Add-RpcRule -Name "$rulePrefix Tailscale TCP $Port" -RemoteAddress $TailscaleNetworks

Write-Host "Configured narrow Compute Kombinat RPC policy for TCP/$Port."
Write-Host "LAN:       $($LanNetworks -join ', ')"
Write-Host "Tailscale: $($TailscaleNetworks -join ', ')"
