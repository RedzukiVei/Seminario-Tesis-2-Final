@echo off
REM Inicia la demo (español/quechua) en el navegador: http://localhost:8501
REM Requiere haber creado el entorno: py -3.11 -m venv .venv  y  .venv\Scripts\python -m pip install -r requirements.txt
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo No se encontro el entorno .venv. Vea el README, seccion 0.
  pause
  exit /b 1
)
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m streamlit run app\demo.py --server.headless false --browser.gatherUsageStats false
