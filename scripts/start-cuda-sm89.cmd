@echo off
setlocal
set "IRO_CUDA_SM89_RF=1"
call "%~dp0start-cuda.cmd" %*
exit /b %errorlevel%
