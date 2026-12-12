# ds_learning: optional name mapping so a PC can open http://dslearn:8501 (pattern: add_camstorm_hosts.ps1).
# Run in an elevated PowerShell on the CLIENT PC (or the host with -ServerIP 127.0.0.1):
#   powershell -ExecutionPolicy Bypass -File add_dslearn_hosts.ps1 -ServerIP 10.196.49.110
#   ... -Remove   to delete the line again
# Phones cannot edit a hosts file: on a phone use http://<host-ip>:8501.
#Requires -RunAsAdministrator
param(
    [string]$ServerIP = "127.0.0.1",
    [switch]$Remove
)
$ErrorActionPreference = "Stop"
$hosts = "$env:SystemRoot\System32\drivers\etc\hosts"
$content = @(Get-Content $hosts)
$kept = $content | Where-Object { $_ -notmatch '\bdslearn\b' }
if ($Remove) {
    Set-Content -Path $hosts -Value $kept -Encoding ASCII
    Write-Host "Removed dslearn from hosts."
} else {
    # replace any old dslearn line (server IP may have changed)
    Set-Content -Path $hosts -Value ($kept + "$ServerIP`tdslearn`t# ds_learning Streamlit app") -Encoding ASCII
    Write-Host "Mapped dslearn -> $ServerIP. Open http://dslearn:8501"
}
ipconfig /flushdns | Out-Null
