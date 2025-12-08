# This script (Windows) sets up a Python environment and installs the dependencies.

# Create virtual environment
py -3.11 -m venv .venv

# Activate virtual environment
& .\.venv\Scripts\Activate.ps1

# Install dependencies
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r backbone\requirements.txt

Write-Host "Virtual environment '.venv' has been set up and dependencies installed."