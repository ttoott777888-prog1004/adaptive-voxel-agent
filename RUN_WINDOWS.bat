@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

REM =========================
REM 실행 설정(원하시는 값으로만 수정)
REM =========================
set "CUBEBIO_TICK_HZ=5"
set "CUBEBIO_MAX_CUBES=1024"
set "CUBEBIO_HOST=127.0.0.1"
set "CUBEBIO_PORT=8000"
set "CUBEBIO_SEED=0"
set "CUBEBIO_ENABLE_MEMORY=1"
set "CUBEBIO_ENABLE_ADAPT=1"

REM =========================
REM Python 런처 선택 (py 우선, 없으면 python)
REM =========================
set "PYLAUNCHER=py -3"
where py >nul 2>nul || set "PYLAUNCHER=python"

REM =========================
REM 1/3: venv 생성
REM =========================
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating venv...
  %PYLAUNCHER% -m venv .venv
  if errorlevel 1 (
    echo Failed to create venv. Ensure Python 3 is installed.
    pause
    exit /b 1
  )
) else (
  echo [1/3] venv already exists.
)

REM =========================
REM 2/3: requirements 변경 시에만 설치
REM =========================
set "HASHFILE=.venv\requirements.sha256"
set "REQHASH="

for /f "tokens=1" %%H in ('certutil -hashfile "requirements.txt" SHA256 ^| find /i /v "hash" ^| find /i /v "certutil"') do (
  set "REQHASH=%%H"
  goto :HASHDONE
)
:HASHDONE

if not defined REQHASH (
  echo Could not compute requirements.txt hash.
  pause
  exit /b 1
)

set "NEEDINSTALL=1"
if exist "%HASHFILE%" (
  set /p OLDHASH=<"%HASHFILE%"
  if /i "!OLDHASH!"=="!REQHASH!" set "NEEDINSTALL=0"
)

if "!NEEDINSTALL!"=="1" (
  echo [2/3] Installing dependencies...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Dependency install failed.
    pause
    exit /b 1
  )
  >"%HASHFILE%" echo !REQHASH!
) else (
  echo [2/3] Dependencies already installed. (requirements.txt unchanged)
)

REM =========================
REM 3/3: 서버 실행
REM =========================
echo [3/3] Starting server...
echo tick_hz=%CUBEBIO_TICK_HZ% max_cubes=%CUBEBIO_MAX_CUBES%
".venv\Scripts\python.exe" run.py

pause
