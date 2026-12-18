@echo off
rem Starts the AIPDD system: pipeline (camera + YOLO + Arduino) and the dashboard.
rem Before running: start "IP Webcam" on the phone (Start server) and plug in the Arduino.
rem If the phone's IP address changes, edit the CAMERA_URL line below.

cd /d "%~dp0"

set CAMERA_URL=http://192.168.1.13:8080/video
set ARDUINO_PORT=auto

start "AIPDD pipeline" cmd /k python run_system.py %CAMERA_URL% --port %ARDUINO_PORT%

echo Waiting for the pipeline to start...
timeout /t 10 /nobreak >nul

start "AIPDD dashboard" cmd /k python -m streamlit run dashboard.py
