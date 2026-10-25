@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Same as start_server.bat, but the client bank is reachable from other
rem devices in the local network. The admin panel stays on this computer only.
set "RBT_HOST=0.0.0.0"

echo [RBT] Local network mode: other devices can open the bank at
powershell.exe -NoProfile -Command "Get-NetIPAddress -AddressFamily IPv4 -PrefixOrigin Dhcp,Manual -ErrorAction SilentlyContinue ^| Where-Object { $_.IPAddress -notlike '169.254.*' -and $_.IPAddress -ne '127.0.0.1' } ^| ForEach-Object { '         http://' + $_.IPAddress + ':8000' }"
echo [RBT] If they cannot connect, allow port 8000 in Windows Firewall (see README).
echo.

call "%~dp0start_server.bat"
