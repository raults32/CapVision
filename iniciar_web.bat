@echo off
REM ==========================================================================
REM  TapaVision AI - inicia el backend local (Fase 9)
REM  Solo VERIFICA el entorno: no instala dependencias, no compila, no genera
REM  certificados ni modifica el firewall. Informa lo que falte y como hacerlo.
REM ==========================================================================
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title TapaVision AI - backend local

echo.
echo  TapaVision AI - backend local
echo  ------------------------------

REM -- 1. Entorno virtual ----------------------------------------------------
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY (
    echo  [FALTA] No se encontro el entorno virtual ^(.venv^).
    echo          Creelo una sola vez:  py -3.12 -m venv .venv
    echo          y luego:              .venv\Scripts\python.exe -m pip install -r requirements.txt
    goto :fail
)
echo  [OK] Entorno virtual: %PY%

REM -- 2. Dependencias de Python (sin importarlas: es rapido) ----------------
"%PY%" -c "import importlib.util as u,sys; m=[n for n in ('fastapi','uvicorn','multipart','cryptography','tensorflow','keras','cv2','numpy') if u.find_spec(n) is None]; print('         Faltan: '+', '.join(m)) if m else None; sys.exit(1 if m else 0)"
if errorlevel 1 (
    echo  [FALTA] Dependencias de Python incompletas. Instale manualmente:
    echo          "%PY%" -m pip install -r requirements.txt
    goto :fail
)
echo  [OK] Dependencias de Python

REM -- 3. Frontend compilado -------------------------------------------------
if not exist "frontend\dist\index.html" (
    echo  [FALTA] La aplicacion web no esta compilada ^(frontend\dist^). Requiere Node.js:
    echo          cd frontend
    echo          npm install
    echo          npm run build
    goto :fail
)
echo  [OK] Frontend compilado ^(frontend\dist^)

REM -- 4. Certificados HTTPS -------------------------------------------------
if not exist "certs\server.crt" goto :nocerts
if not exist "certs\server.key" goto :nocerts
echo  [OK] Certificados HTTPS ^(certs\server.crt^)
goto :firewall
:nocerts
echo  [FALTA] No hay certificados HTTPS. Safari solo permite la camara con HTTPS.
echo          Generelos:  "%PY%" -m scripts.generate_certs
echo          y confie la CA en el iPhone ^(docs\conexion_iphone.md^).
goto :fail

REM -- 5. Firewall (solo se consulta) ----------------------------------------
:firewall
netsh advfirewall firewall show rule name="TapaVision AI" >nul 2>&1
if errorlevel 1 (
    echo  [PENDIENTE] No existe la regla de firewall "TapaVision AI" ^(puerto 8000, red privada^).
    echo          Si el iPhone no conecta, creela en PowerShell como administrador:
    echo          New-NetFirewallRule -DisplayName "TapaVision AI" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
) else (
    echo  [OK] Regla de firewall "TapaVision AI"
)

REM -- 6. Arranque -----------------------------------------------------------
echo.
echo  Iniciando el backend ^(Ctrl+C para detener^)...
"%PY%" -m backend.main
set "CODE=%ERRORLEVEL%"
echo.
echo  Backend detenido ^(codigo %CODE%^).
pause
exit /b %CODE%

:fail
echo.
echo  No se inicio el backend. Corrija lo indicado y vuelva a ejecutar iniciar_web.bat
pause
exit /b 1
