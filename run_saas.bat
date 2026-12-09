@echo off
title Retail Vision AI - Tam SaaS MVP (FastAPI + Next.js)
cd /d "%~dp0"
echo ============================================================
echo   RETAIL VISION AI - TAM SAAS MVP (v3.5 GPU)
echo   - FastAPI Backend & Legacy UI : http://127.0.0.1:8000
echo   - Next.js SaaS Ana Arayuz     : http://localhost:3000
echo ============================================================
echo Eski port 8000/3000 surecleri temizleniyor...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING"') do taskkill /F /PID %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":3000 " ^| findstr "LISTENING"') do taskkill /F /PID %%a >nul 2>&1
timeout /t 1 /nobreak >nul
start "Retail Vision FastAPI (GPU)" cmd /k "cd /d %~dp0 && .venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul
start "Retail Vision Next.js SaaS" cmd /k "cd /d %~dp0frontend_saas && npm run start"
timeout /t 3 /nobreak >nul
start "" http://localhost:3000
