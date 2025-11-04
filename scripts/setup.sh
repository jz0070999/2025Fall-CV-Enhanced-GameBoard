#!/bin/bash

# This script (macOS/Linux) sets up a Python environment and installs the dependencies.

# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

echo "Virtual environment '.venv' has been set up and dependencies installed."