@echo off
REM Lanzador: permite ejecutar el script sin cambiar la ExecutionPolicy del sistema.
REM Ejemplo:  bench_rapido.bat -Solo "gpt-oss-20b,lfm2.5-8b-q4"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bench_rapido.ps1" %*
