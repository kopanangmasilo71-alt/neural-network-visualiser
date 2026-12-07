@echo off
setlocal enabledelayedexpansion

if "%~1"=="" (
  echo Usage: load-model.cmd ^<path-to-model-file^> [server-url]
  echo Supported formats: .h5, .keras, .pt, .pth, .onnx, .json
  exit /b 1
)

set "MODEL_PATH=%~1"
set "SERVER_URL=%~2"

if "%SERVER_URL%"=="" (
  if exist "%~dp0..\.chromatic-url" (
    set /p SERVER_URL=<"%~dp0..\.chromatic-url"
  ) else (
    set "SERVER_URL=http://localhost:3456"
  )
)

if not exist "%MODEL_PATH%" (
  echo Error: File not found: "%MODEL_PATH%"
  exit /b 1
)

for %%F in ("%MODEL_PATH%") do set "FILE_NAME=%%~nxF"

echo Uploading "%FILE_NAME%" to %SERVER_URL% ...
curl.exe -sS -X POST "%SERVER_URL%/api/models/import?filename=%FILE_NAME%" ^
  -H "Content-Type: application/octet-stream" ^
  --data-binary "@%MODEL_PATH%"

echo.
endlocal
