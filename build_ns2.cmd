@echo off
setlocal
set "PYTHONUTF8=1"
call "%~dp0build_exe.bat" --ns2 %*
exit /b %ERRORLEVEL%
