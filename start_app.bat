@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

:: ================== НАСТРОЙКИ ==================
set "PROJECT_DIR=C:\Users\PC\Documents\GitHub\AGIISO"
set "NGINX_DIR=C:\nginx"
set "LOG_FILE=%PROJECT_DIR%\messenger.log"
set "PID_FILE=%PROJECT_DIR%\app.pid"
set "AUTORESTART_FLAG=%TEMP%\darkmessenger_autorestart.flag"
:: ==============================================

if not exist "%PROJECT_DIR%" (
    echo [ERROR] Project folder not found: %PROJECT_DIR%
    pause
    exit /b 1
)

:: Авто-восстановление после падения
if "%1"=="--autorestart" (
    del "%AUTORESTART_FLAG%" 2>nul
    goto START_SILENT
)
if exist "%AUTORESTART_FLAG%" (
    echo [WARN] Server crashed, restarting...
    timeout /t 3 /nobreak >nul
    goto START_SILENT
)

:MENU
cls
echo =========================================
echo   DARK MESSENGER SERVER CONTROLLER
echo =========================================
echo  1. Start (Stable)
echo  2. Start (Dev, auto-reload)
echo  3. Stop Server
echo  4. Status
echo  5. Monitor (auto-restart on crash)
echo  6. Show Logs
echo  0. Exit
echo =========================================
set /p choice="> "
if "%choice%"=="1" set MODE=stable & goto START
if "%choice%"=="2" set MODE=dev & goto START
if "%choice%"=="3" goto STOP
if "%choice%"=="4" goto STATUS
if "%choice%"=="5" goto MONITOR
if "%choice%"=="6" goto LOGS
if "%choice%"=="0" exit /b
goto MENU

:START
cls
echo Starting server in %MODE% mode...
goto START_SILENT

:START_SILENT
cd /d "%PROJECT_DIR%"

:: Запуск Nginx (если есть)
if exist "%NGINX_DIR%\nginx.exe" (
    echo [1/3] Starting Nginx...
    cd /d "%NGINX_DIR%"
    tasklist /fi "imagename eq nginx.exe" 2>nul | find /i "nginx.exe" >nul
    if errorlevel 1 (
        start /b nginx.exe >nul 2>&1
        echo   Nginx started.
    ) else (
        echo   Nginx already running.
    )
)

:: Активация venv
if exist "%PROJECT_DIR%\venv\Scripts\activate.bat" (
    echo [2/3] Activating venv...
    call "%PROJECT_DIR%\venv\Scripts\activate.bat"
)

:: Очистка старого PID
if exist "%PID_FILE%" del "%PID_FILE%" >nul 2>&1

:: Запуск Uvicorn (слушаем все интерфейсы)
echo [3/3] Starting Uvicorn...
echo.
echo Server is RUNNING at http://0.0.0.0:8000
echo (accessible from network via your public IP and domain if port forwarding is set)
echo Press CTRL+C to stop.
echo.

cd /d "%PROJECT_DIR%"
if "%MODE%"=="dev" (
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
) else (
    uvicorn main:app --host 0.0.0.0 --port 8000
)

:: Сюда попадаем после остановки
set EXIT_CODE=%errorlevel%

:: Остановка Nginx
if exist "%NGINX_DIR%\nginx.exe" (
    cd /d "%NGINX_DIR%"
    nginx.exe -s stop >nul 2>&1 || taskkill /f /im nginx.exe >nul 2>&1
)

:: Если аварийное завершение (не Ctrl+C), ставим флаг для авто-восстановления
if %EXIT_CODE% neq 0 (
    if "%1" neq "--autorestart" (
        echo %TIME% - Server crashed (code %EXIT_CODE%) >> "%LOG_FILE%"
        echo autorestart > "%AUTORESTART_FLAG%" 2>nul
    )
)

echo Server stopped.
if exist "%AUTORESTART_FLAG%" (
    echo Auto-recovery: restarting in 5s...
    timeout /t 5 /nobreak >nul
    del "%AUTORESTART_FLAG%" 2>nul
    set MODE=stable
    goto START_SILENT
)
pause
goto MENU

:STOP
cls
echo Stopping server...
del "%AUTORESTART_FLAG%" 2>nul
if exist "%NGINX_DIR%\nginx.exe" (
    cd /d "%NGINX_DIR%"
    nginx.exe -s stop >nul 2>&1 || taskkill /f /im nginx.exe >nul 2>&1
)
taskkill /f /im python.exe >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8000 ^| findstr LISTENING 2^>nul') do (
    taskkill /f /pid %%a >nul 2>&1
)
echo Server stopped.
pause
goto MENU

:STATUS
cls
echo SERVER STATUS:
echo ---------------
echo Nginx:
tasklist /fi "imagename eq nginx.exe" 2>nul | find /i "nginx.exe" >nul && echo   RUNNING || echo   NOT RUNNING
echo.
echo Port 8000:
netstat -ano | findstr ":8000.*LISTENING" >nul && echo   LISTENING || echo   NOT LISTENING
echo.
curl -s -o nul -w "Health check: %%{http_code}" http://127.0.0.1:8000/health 2>nul || echo Health check: FAILED
echo.
pause
goto MENU

:MONITOR
cls
echo Monitor mode: server will auto-restart on crash.
echo Close this window to stop.
echo.
:MONITOR_LOOP
cd /d "%PROJECT_DIR%"
if exist "%PROJECT_DIR%\venv\Scripts\activate.bat" call "%PROJECT_DIR%\venv\Scripts\activate.bat" >nul 2>&1
set MODE=stable
uvicorn main:app --host 0.0.0.0 --port 8000
if errorlevel 1 (
    echo %TIME% - Crash, restarting in 5s... >> "%LOG_FILE%"
    timeout /t 5 /nobreak >nul
    goto MONITOR_LOOP
)
exit /b 0

:LOGS
cls
if exist "%LOG_FILE%" (
    echo Last 20 lines of log:
    echo -----------------------
    powershell -Command "Get-Content '%LOG_FILE%' -Tail 20"
) else (
    echo Log file not found.
)
pause
goto MENU