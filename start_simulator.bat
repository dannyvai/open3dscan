@echo off
rem Runs the scanner against a simulated camera + turntable (no hardware needed)
cd /d "%~dp0"
uv run open3dscan --sim %*
