@echo off
chcp 65001 >nul
title 麦弦翻唱 API - 一键无损更新
cd /d "%~dp0"

set "PY_CMD="
if exist "%~dp0runtime\service-venv\Scripts\python.exe" (
  set "PY_CMD="%~dp0runtime\service-venv\Scripts\python.exe""
)
if not defined PY_CMD (
  where py >nul 2>&1 && (
    py -3.11 --version >nul 2>&1 && set "PY_CMD=py -3.11"
    if not defined PY_CMD (
      py -3.10 --version >nul 2>&1 && set "PY_CMD=py -3.10"
    )
    if not defined PY_CMD (
      py -3.12 --version >nul 2>&1 && set "PY_CMD=py -3.12"
    )
    if not defined PY_CMD (
      py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
    )
  )
)
if not defined PY_CMD (
  where python >nul 2>&1 && set "PY_CMD=python"
)

if not defined PY_CMD (
  echo 未检测到 Python 3.10 ~ 3.12，请先运行「一键安装与启动.bat」或安装 Python。
  pause
  exit /b 1
)

echo.
echo 正在准备无损更新麦弦翻唱 API（将保留全部虚拟环境、模型、配置与常唱曲库）...
%PY_CMD% "%~dp0scripts\oneclick_setup.py" --update %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo 更新未完成（错误码 %RC%），旧代码备份位于 runtime 目录，排查后可重试。
  pause
)
exit /b %RC%
