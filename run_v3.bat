@echo off
title Retail Vision AI v3 (Python CV Engine + Catalox UI)
cd /d "%~dp0"
echo ============================================================
echo   RETAIL VISION AI v3 - Single-Port Python CV + Preact UI
echo   URL : http://127.0.0.1:8080
echo ============================================================
..\v1\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8080
