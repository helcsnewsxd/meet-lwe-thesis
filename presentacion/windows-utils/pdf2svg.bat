@echo off
setlocal

if "%~1"=="" (
  echo Uso: pdf2svg archivo.pdf
  exit /b 1
)

if /i not "%~x1"==".pdf" (
  echo Error: el archivo de entrada debe ser un PDF.
  exit /b 1
)

if not exist "%~f1" (
  echo Error: no se encontro "%~f1".
  exit /b 1
)

where pdftocairo >nul 2>nul
if errorlevel 1 (
  echo Error: no se encontro pdftocairo. Instala Poppler o agrega pdftocairo al PATH.
  exit /b 1
)

pushd "%~dp1"
pdftocairo -svg "%~nx1" "%~n1.svg"
set "resultado=%ERRORLEVEL%"
popd
exit /b %resultado%
