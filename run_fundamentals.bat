@echo off
echo ============================================
echo  Fundamental Growth Analyzer
echo  %date% %time%
echo ============================================

cd /d "%~dp0"

if "%~1"=="" (
    set /p TICKER="Enter ticker symbol(s), space-separated: "
) else (
    set TICKER=%*
)

python analyze_fundamentals.py %TICKER%

echo.
echo Done. Press any key to close.
pause >nul
