@echo off
rem Creates the virtual environment .venv and installs everything clean.py needs.
rem Double-click this file, or run it from a command prompt.
setlocal
cd /d "%~dp0"

set "PYTHON="
for %%V in (3.12 3.11 3.13 3.10) do if not defined PYTHON (
    py -%%V -c "import sys" >nul 2>&1 && set "PYTHON=py -%%V"
)
if not defined PYTHON (
    python -c "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))" >nul 2>&1 && set "PYTHON=python"
)
if not defined PYTHON goto no_python

%PYTHON% -c "import struct, sys; sys.exit(struct.calcsize('P') != 8)"
if errorlevel 1 goto wrong_python

if exist ".venv\Scripts\python.exe" goto install
echo Creating the virtual environment...
%PYTHON% -m venv .venv
if errorlevel 1 goto failed

:install
echo Installing NumPy and PyTorch. This can take a few minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo Checking the installation...
".venv\Scripts\python.exe" -c "import neural; neural.load('elaborate')"
if errorlevel 1 goto failed

echo.
echo Ready. To clean a file, open a command prompt in this folder and type:
echo     .venv\Scripts\python clean.py my_song.wav
echo The result is written to the folder "cleaned".
pause
exit /b 0

:no_python
echo Python 3.10, 3.11, 3.12 or 3.13 was not found.
echo Install 3.12 from https://www.python.org/downloads/ and run this file again.
pause
exit /b 1

:wrong_python
echo This Python is a 32-bit version. PyTorch needs the 64-bit version of Python.
pause
exit /b 1

:failed
echo.
echo Something went wrong. Read the messages above.
echo If it keeps failing, delete the folder .venv and run this file again.
pause
exit /b 1
