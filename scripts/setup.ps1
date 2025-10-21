# This script (Windows) sets up a Python environment and installs the dependencies.

# Create virtual environment
python -3.11 -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

Write-Host "Virtual environment '.venv' has been set up and dependencies installed."