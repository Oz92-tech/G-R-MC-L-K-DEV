@echo off
title Retail Vision AI v2 — Ultra-Low RAM Rust Engine
cd /d "%~dp0"
echo ============================================================
echo   RETAIL VISION AI v2 (Rust Axum + ONNX + Sensor Hub + UI)
echo   - Tek Sunucu ve Arayuz : http://127.0.0.1:8080
echo ============================================================
if exist "target\release\retail-vision-v2.exe" (
    start "" http://127.0.0.1:8080
    target\release\retail-vision-v2.exe
) else if exist "target\debug\retail-vision-v2.exe" (
    start "" http://127.0.0.1:8080
    target\debug\retail-vision-v2.exe
) else (
    echo Once derleme yapiliyor...
    cargo run --release -p server-api
)
