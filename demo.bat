@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv. Follow the Windows setup commands in README.md.
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -m duckdemo %*
set "app_exit=%errorlevel%"
popd
exit /b %app_exit%
