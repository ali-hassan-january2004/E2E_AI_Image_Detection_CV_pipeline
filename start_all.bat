@echo off
setlocal

set "PROJECT_ROOT=%~dp0"

start "AI Detector Backend" cmd /k "cd /d "%PROJECT_ROOT%" && "%PROJECT_ROOT%venv\Scripts\python.exe" -m uvicorn api.main:app --reload"
start "AI Detector Frontend" cmd /k "cd /d "%PROJECT_ROOT%frontend" && call npm.cmd run dev"

echo Backend and frontend are starting in separate terminals.
echo Backend:  http://localhost:8000
echo Frontend: http://localhost:5173
