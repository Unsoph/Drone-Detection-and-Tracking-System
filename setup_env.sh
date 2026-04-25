#!/bin/bash
# Setup script for Drone Detection System on Apple M4 (macOS ARM64)
# This script creates a fresh Python 3.11 environment to bypass the known Python 3.13 PyTorch bug.

echo "=========================================================="
echo " Setting up M4-Optimized YOLOv8 Environment"
echo "=========================================================="

# Require python3.11 or python3.10
if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_CMD="python3.11"
elif command -v python3.10 >/dev/null 2>&1; then
    PYTHON_CMD="python3.10"
else
    echo "[ERROR] Python 3.11 or 3.10 is required."
    echo "Please install it via Homebrew: brew install python@3.11"
    exit 1
fi

echo "[INFO] Using $PYTHON_CMD to create virtual environment..."

# Create venv
ENV_DIR=".venv"
$PYTHON_CMD -m venv $ENV_DIR

echo "[INFO] Activating environment..."
source $ENV_DIR/bin/activate

echo "[INFO] Upgrading pip..."
pip install --upgrade pip

echo "[INFO] Installing PyTorch for MPS (Metal Performance Shaders)..."
# PyTorch natively supports MPS on recent versions, standard install is fine.
pip install torch torchvision torchaudio

echo "[INFO] Installing Ultralytics and Tracking Dependencies..."
pip install ultralytics motmetrics lapx

echo "=========================================================="
echo " Setup Complete!"
echo " To activate this environment in the future, run:"
echo " source .venv/bin/activate"
echo "=========================================================="
