@echo off
setlocal enabledelayedexpansion
echo ============================================
echo  Fundamental Growth Analyzer - Backtest Mode
echo  %date% %time%
echo ============================================

cd /d "%~dp0"

set TICKER=%~1
set QUARTERS=%~2

if "%TICKER%"=="" (
    set /p TICKER="Enter ticker symbol: "
)

if "%QUARTERS%"=="" (
    set /p QUARTERS="Number of quarters to backtest [6]: "
)

if "!QUARTERS!"=="" set QUARTERS=6

echo.
echo  Running !QUARTERS!-quarter backtest for !TICKER!...
echo.

python analyze_fundamentals.py !TICKER! --backtest !QUARTERS!

echo.
echo Done. Press any key to close.
pause >nul
