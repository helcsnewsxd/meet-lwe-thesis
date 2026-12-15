@echo off
setlocal

if "%~1"=="" (
  echo Uso: tex2svg archivo.tex
  exit /b 1
)

pushd "%~dp1"
latex -interaction=nonstopmode -halt-on-error "%~nx1"
if errorlevel 1 (
  popd
  exit /b 1
)

dvisvgm --no-fonts --exact "%~n1.dvi" -o "%~n1.svg"
set "resultado=%ERRORLEVEL%"
popd
exit /b %resultado%