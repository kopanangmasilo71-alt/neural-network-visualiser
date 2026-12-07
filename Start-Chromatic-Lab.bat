@echo off
title Chromatic Neural Lab
cd /d "%~dp0"

if exist "dist-win\server.cjs" if exist "dist-win\dist\index.html" (
  where node >nul 2>nul
  if not errorlevel 1 (
    echo Starting Chromatic Neural Lab [Prebuilt Portable Fast-Start]...
    node dist-win\server.cjs --prod --port 3456 --auto-port --open
    if errorlevel 1 pause
    exit /b 0
  )
)

where node >nul 2>nul
if errorlevel 1 (
  echo [Error] Node.js is not installed or not in PATH.
  echo Please install Node.js LTS from https://nodejs.org/ and double-click this file again.
  pause
  exit /b 1
)

if not exist "node_modules\tsx" (
  echo First-time setup: installing dependencies...
  call npm install --legacy-peer-deps
  if errorlevel 1 (
    echo [Error] Failed to install dependencies.
    pause
    exit /b 1
  )
)

if "%~1"=="--dev" (
  echo Starting Chromatic Neural Lab in Dev Mode...
  npx tsx server.ts --port 3456 --auto-port --open
  if errorlevel 1 pause
  exit /b 0
)

if not exist "dist\index.html" (
  echo First-time optimization: building fast production frontend bundle...
  call npm run build
  if errorlevel 1 (
    echo [Error] Production build failed. Falling back to dev server...
    npx tsx server.ts --port 3456 --auto-port --open
    exit /b 0
  )
)

echo.
echo Starting Chromatic Neural Lab [Fast Prebuilt Mode] on a free port from 3456...
echo Your default web browser will open automatically. Keep this window open while using the app.
echo.

npx tsx server.ts --prod --port 3456 --auto-port --open
if errorlevel 1 (
  echo.
  echo Server stopped unexpectedly.
  pause
)
