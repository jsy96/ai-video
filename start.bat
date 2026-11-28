@echo off
REM One-click start script for the AI video evaluation web app.
REM Requires uv-managed Python (https://docs.astral.sh/uv/).

cd /d "%~dp0"

echo Starting AI video evaluation app...
echo Open http://127.0.0.1:8000 in your browser after the server is up.
echo.

uv run app.py

echo.
echo Server exited.
pause
