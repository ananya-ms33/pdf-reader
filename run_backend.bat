@echo off
echo Starting AI Document Assistant Backend...
cd backend
..\venv\Scripts\uvicorn main:app --reload --port 8000
pause
