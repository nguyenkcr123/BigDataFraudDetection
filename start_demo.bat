@echo off
setlocal
cd /d "%~dp0"
title Khoi Dong He Thong Fraud Detection
echo ========================================================
echo   DANG KHOI DONG HE THONG PHAT HIEN GIAN LAN (DEMO)
echo ========================================================
echo.
if not defined FRAUD_MODEL_SOURCES if exist "data\experiments\paysim.joblib" if exist "data\experiments\ecommerce.joblib" set "FRAUD_MODEL_SOURCES=paysim,ecommerce"
if not defined FRAUD_MODEL_SOURCES if exist "data\experiments\paysim.joblib" set "FRAUD_MODEL_SOURCES=paysim"
if not defined FRAUD_MODEL_SOURCES if exist "data\experiments\ecommerce.joblib" set "FRAUD_MODEL_SOURCES=ecommerce"
if exist "data\paysim.csv" if exist "data\experiments\paysim.joblib" (
    if not defined DEMO_PAYSIM_PATH if exist "data\experiments\paysim_test.csv" set "DEMO_PAYSIM_PATH=data/experiments/paysim_test.csv"
    if not defined DEMO_PAYSIM_PATH set "DEMO_PAYSIM_PATH=data/paysim.csv"
    if not defined DEMO_MIN_STEP set "DEMO_MIN_STEP=601"
    if not defined DEMO_REPLAY_LIMIT set "DEMO_REPLAY_LIMIT=1500"
)
docker compose -f docker-compose.demo.yml up -d
if errorlevel 1 (
    echo [ERROR] Khong the khoi dong Docker Compose.
    pause
    exit /b 1
)
echo.
echo [OK] He thong da khoi dong thanh cong!
echo Dang mo Dashboard tren trinh duyet...
timeout /t 3 >nul
start http://localhost:8501
echo.
echo Nhan phim bat ky de dong cua so nay...
pause >nul
