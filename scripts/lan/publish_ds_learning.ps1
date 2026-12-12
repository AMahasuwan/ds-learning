# ds_learning: publish the Streamlit app (TCP 8501) to the company LAN, e.g. for a phone.
# Run ONCE on the HOST PC in an elevated PowerShell (same pattern as the CAMSTORM publish_server.ps1):
#   powershell -ExecutionPolicy Bypass -File C:\work\other\ds_learning\scripts\lan\publish_ds_learning.ps1
# Undo:
#   powershell -ExecutionPolicy Bypass -File C:\work\other\ds_learning\scripts\lan\publish_ds_learning.ps1 -Remove
# Idempotent: re-running does not duplicate rules.
#Requires -RunAsAdministrator
param(
    [switch]$Remove,
    [int]$Port = 8501
)
$ErrorActionPreference = "Stop"
$fwName  = "DSLearning-$Port"
$hvName  = "DSLearning-WSL-$Port"
$wslVm   = "{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}"   # WSL VMCreatorId (Hyper-V firewall)
$hasHv   = [bool](Get-Command New-NetFirewallHyperVRule -ErrorAction SilentlyContinue)

if ($Remove) {
    Get-NetFirewallRule -DisplayName $fwName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    if ($hasHv) { Get-NetFirewallHyperVRule -Name $hvName -ErrorAction SilentlyContinue | Remove-NetFirewallHyperVRule }
    netsh interface portproxy delete v4tov4 listenport=$Port listenaddress=0.0.0.0 2>$null | Out-Null
    Write-Host "Removed $fwName, $hvName and any portproxy on $Port."
    return
}

# 1) Windows Firewall inbound rule
if (-not (Get-NetFirewallRule -DisplayName $fwName -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName $fwName -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Any | Out-Null
}
# 2) WSL2 inbound traffic is also filtered by the Hyper-V firewall
if ($hasHv -and -not (Get-NetFirewallHyperVRule -Name $hvName -ErrorAction SilentlyContinue)) {
    New-NetFirewallHyperVRule -Name $hvName -DisplayName $hvName -Direction Inbound -VMCreatorId $wslVm -Protocol TCP -LocalPorts $Port -Action Allow | Out-Null
}

# Host LAN IPv4 address(es)
$hostIps = @(Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.InterfaceAlias -notmatch 'Loopback|vEthernet' -and $_.IPAddress -notlike '169.254.*' } |
    Select-Object -ExpandProperty IPAddress)

# 3) Portproxy only if WSL has its own (NAT) IP. In virtioproxy/mirrored mode WSL shares the host IP: no proxy.
$wslIp = $null
try { $wslIp = ((wsl.exe hostname -I) -split '\s+' | Where-Object { $_ -match '^\d+\.\d+\.\d+\.\d+$' -and $_ -notlike '169.254.*' } | Select-Object -First 1) } catch { }
if ($wslIp -and ($hostIps -notcontains $wslIp)) {
    netsh interface portproxy delete v4tov4 listenport=$Port listenaddress=0.0.0.0 2>$null | Out-Null
    netsh interface portproxy add v4tov4 listenport=$Port listenaddress=0.0.0.0 connectport=$Port connectaddress=$wslIp | Out-Null
    Write-Host "WSL uses its own IP ($wslIp): portproxy 0.0.0.0:$Port -> ${wslIp}:$Port added."
} else {
    Write-Host "WSL shares the host IP ($wslIp): no portproxy needed."
}

Write-Host "Published ds_learning on TCP $Port. Host = $env:COMPUTERNAME"
foreach ($ip in $hostIps) { Write-Host "  Phone / other device: http://${ip}:$Port" }
Write-Host "  Start the app in WSL: bash scripts/lan/run_lan.sh"
Write-Host "  Optional PC name 'dslearn': run scripts\lan\add_dslearn_hosts.ps1 -ServerIP <host-ip> (admin) on the PC"
