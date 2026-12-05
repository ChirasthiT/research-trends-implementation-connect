@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto try311
py -3.12 -m venv .venv
if errorlevel 1 exit /b 1
goto install
:try311
py -3.11 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto nopython
py -3.11 -m venv .venv
if errorlevel 1 exit /b 1
:install
".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)] and sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto badvenv
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -c "import torch, torch_geometric; print('Ready:', torch.__version__, 'PyG', torch_geometric.__version__)"
exit /b %errorlevel%
:nopython
echo Install 64-bit CPython 3.12 with the Windows py launcher, then rerun setup.cmd.
echo CPython 3.11 x64 is also supported. Run py -0p to list your interpreters.
exit /b 1
:badvenv
echo The local .venv uses an incompatible interpreter. Rename that folder and rerun setup.cmd.
exit /b 1
