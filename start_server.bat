@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "RBT_PROJECT_DIR=%CD%"
set "RBT_VENV_DIR=%RBT_PROJECT_DIR%\.venv"
set "RBT_PYTHON=%RBT_VENV_DIR%\Scripts\python.exe"
set "RBT_REQUIREMENTS_FILE=%RBT_PROJECT_DIR%\requirements.txt"
set "RBT_REQUIREMENTS_STAMP=%RBT_VENV_DIR%\.requirements.sha256"
set "RBT_SITE_FILE=%RBT_PROJECT_DIR%\site\site.html"
set "RBT_ADMIN_SITE_FILE=%RBT_PROJECT_DIR%\admin\admin.html"
set "RBT_BANK_HEALTH_URL=http://127.0.0.1:8000/api/health"
set "RBT_ADMIN_HEALTH_URL=http://127.0.0.1:8001/admin-api/health"

echo [RBT] Project: %RBT_PROJECT_DIR%

if not exist "%RBT_REQUIREMENTS_FILE%" (
    echo [RBT] ERROR: requirements.txt was not found.
    goto :failed
)

if not exist "%RBT_SITE_FILE%" (
    echo [RBT] ERROR: site\site.html was not found.
    goto :failed
)

if not exist "%RBT_ADMIN_SITE_FILE%" (
    echo [RBT] ERROR: admin\admin.html was not found.
    goto :failed
)

if not exist "%RBT_PROJECT_DIR%\run_admin.py" (
    echo [RBT] ERROR: run_admin.py was not found.
    goto :failed
)

if not exist "%RBT_PYTHON%" (
    echo [RBT] Creating virtual environment in .venv...
    where py.exe >nul 2>&1
    if not errorlevel 1 (
        py.exe -3 -m venv "%RBT_VENV_DIR%"
    ) else (
        where python.exe >nul 2>&1
        if errorlevel 1 (
            echo [RBT] ERROR: Python 3 was not found in PATH.
            echo [RBT] Install Python 3 and run this file again.
            goto :failed
        )
        python.exe -m venv "%RBT_VENV_DIR%"
    )
    if errorlevel 1 (
        echo [RBT] ERROR: Could not create .venv.
        goto :failed
    )
)

call :requirements_are_current
if errorlevel 1 (
    echo [RBT] Installing project dependencies...
    "%RBT_PYTHON%" -m pip install --disable-pip-version-check -r "%RBT_REQUIREMENTS_FILE%"
    if errorlevel 1 (
        echo [RBT] ERROR: Dependency installation failed.
        goto :failed
    )
    powershell.exe -NoProfile -Command "(Get-FileHash -Algorithm SHA256 -LiteralPath $env:RBT_REQUIREMENTS_FILE).Hash ^| Set-Content -NoNewline -Encoding ascii -LiteralPath $env:RBT_REQUIREMENTS_STAMP"
    if errorlevel 1 (
        echo [RBT] WARNING: Could not save the dependency checksum.
    )
) else (
    echo [RBT] Dependencies are already installed.
)

call :bank_server_is_ready
if not errorlevel 1 (
    echo [RBT] Client API is already running at http://127.0.0.1:8000.
    goto :bank_ready
)

call :bank_port_is_in_use
if not errorlevel 1 (
    echo [RBT] ERROR: Port 8000 is occupied by an old or incompatible service.
    echo [RBT] Close the old server window and run start_server.bat again.
    goto :failed
)

echo [RBT] Starting client API in a separate window...
set "RBT_STARTED_BANK=1"
start "RBT Client API - port 8000" "%ComSpec%" /k ""%RBT_PYTHON%" "%RBT_PROJECT_DIR%\run.py""

call :wait_for_bank
if errorlevel 1 (
    echo [RBT] ERROR: The client API did not become ready in time.
    echo [RBT] Check the "RBT Client API - port 8000" window for details.
    goto :failed
)
echo [RBT] Client API is ready.

:bank_ready
call :admin_server_is_ready
if not errorlevel 1 (
    echo [RBT] Admin API is already running at http://127.0.0.1:8001.
    goto :open_sites
)

call :admin_port_is_in_use
if not errorlevel 1 (
    echo [RBT] ERROR: Port 8001 is occupied by another service.
    echo [RBT] Close that service and run start_server.bat again.
    goto :failed
)

echo [RBT] Starting admin API in a separate window...
set "RBT_STARTED_ADMIN=1"
start "RBT Admin API - port 8001" "%ComSpec%" /k ""%RBT_PYTHON%" "%RBT_PROJECT_DIR%\run_admin.py""

call :wait_for_admin
if errorlevel 1 (
    echo [RBT] ERROR: The admin API did not become ready in time.
    echo [RBT] Check the "RBT Admin API - port 8001" window for details.
    goto :failed
)
echo [RBT] Admin API is ready.

:open_sites
echo [RBT] Opening the client bank and admin dashboard...
start "" "%RBT_SITE_FILE%"
start "" "%RBT_ADMIN_SITE_FILE%"
if defined RBT_STARTED_BANK echo [RBT] Stop the client API with Ctrl+C in its server window.
if defined RBT_STARTED_ADMIN echo [RBT] Stop the admin API with Ctrl+C in its server window.
exit /b 0

:requirements_are_current
if not exist "%RBT_REQUIREMENTS_STAMP%" exit /b 1
powershell.exe -NoProfile -Command "$expected = (Get-Content -Raw -LiteralPath $env:RBT_REQUIREMENTS_STAMP).Trim(); $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $env:RBT_REQUIREMENTS_FILE).Hash; if ($expected -eq $actual) { exit 0 } else { exit 1 }" >nul 2>&1
exit /b %errorlevel%

:bank_server_is_ready
powershell.exe -NoProfile -Command "try { $health = Invoke-RestMethod -Uri $env:RBT_BANK_HEALTH_URL -TimeoutSec 2; if ($health.status -eq 'ok' -and $health.multi_user -eq $true -and [int]$health.api_version -ge 2) { exit 0 }; exit 1 } catch { exit 1 }" >nul 2>&1
exit /b %errorlevel%

:admin_server_is_ready
powershell.exe -NoProfile -Command "try { $health = Invoke-RestMethod -Uri $env:RBT_ADMIN_HEALTH_URL -TimeoutSec 2; if ($health.status -eq 'ok' -and [int]$health.admin_api_version -ge 1) { exit 0 }; exit 1 } catch { exit 1 }" >nul 2>&1
exit /b %errorlevel%

:bank_port_is_in_use
powershell.exe -NoProfile -Command "$listener = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue ^| Select-Object -First 1; if ($null -ne $listener) { exit 0 } else { exit 1 }" >nul 2>&1
exit /b %errorlevel%

:admin_port_is_in_use
powershell.exe -NoProfile -Command "$listener = Get-NetTCPConnection -LocalPort 8001 -State Listen -ErrorAction SilentlyContinue ^| Select-Object -First 1; if ($null -ne $listener) { exit 0 } else { exit 1 }" >nul 2>&1
exit /b %errorlevel%

:wait_for_bank
powershell.exe -NoProfile -Command "for ($attempt = 0; $attempt -lt 40; $attempt++) { try { $health = Invoke-RestMethod -Uri $env:RBT_BANK_HEALTH_URL -TimeoutSec 2; if ($health.status -eq 'ok' -and $health.multi_user -eq $true -and [int]$health.api_version -ge 2) { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 }; exit 1" >nul 2>&1
exit /b %errorlevel%

:wait_for_admin
powershell.exe -NoProfile -Command "for ($attempt = 0; $attempt -lt 40; $attempt++) { try { $health = Invoke-RestMethod -Uri $env:RBT_ADMIN_HEALTH_URL -TimeoutSec 2; if ($health.status -eq 'ok' -and [int]$health.admin_api_version -ge 1) { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 }; exit 1" >nul 2>&1
exit /b %errorlevel%

:failed
echo.
echo Press any key to close this window.
pause >nul
exit /b 1
