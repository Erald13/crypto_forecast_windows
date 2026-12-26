@echo off
cd /d "%~dp0"
if not exist .venv py -3.11 -m venv .venv || goto :failed
call .venv\Scripts\activate.bat || goto :failed
python -m pip install --upgrade pip || goto :failed
pip install -r requirements.txt || goto :failed
python setup.py build_exe || goto :failed
echo.
echo Done. Run build\CryptoForecast\CryptoForecast.exe
pause
exit /b 0
:failed
echo.
echo Build failed. Copy the messages above.
pause
exit /b 1
