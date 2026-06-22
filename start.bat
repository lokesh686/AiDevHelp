@echo off
echo ============================================
echo  DevCopilot Agent - Startup Script
echo ============================================

REM Check if .env exists
if not exist ".env" (
  echo [ERROR] .env file not found!
  echo Please create .env and add your GEMINI_API_KEY
  echo Get a FREE key at: https://aistudio.google.com/apikey
  pause
  exit /b 1
)

REM Check if GEMINI_API_KEY is set in .env
findstr /C:"GEMINI_API_KEY=" .env | findstr /V /C:"GEMINI_API_KEY=$" | findstr /V /C:"GEMINI_API_KEY= " > nul
if errorlevel 1 (
  echo.
  echo [WARNING] GEMINI_API_KEY appears to be empty in .env
  echo Get a FREE key at: https://aistudio.google.com/apikey
  echo.
)

echo.
echo [1/2] Starting FastAPI server on http://localhost:8000 ...
start "DevCopilot API" cmd /k "uvicorn api.fastapi_server:app --reload --host 0.0.0.0 --port 8000"

REM Wait for API to start
timeout /t 3 /nobreak > nul

echo [2/2] Starting Streamlit UI on http://localhost:8501 ...
start "DevCopilot UI" cmd /k "streamlit run frontend/streamlit_app.py"

echo.
echo ============================================
echo  DevCopilot is running!
echo.
echo  API:  http://localhost:8000
echo  Docs: http://localhost:8000/docs
echo  UI:   http://localhost:8501
echo ============================================
echo.
pause
