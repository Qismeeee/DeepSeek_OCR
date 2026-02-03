#!/bin/bash

# DeepSeek-OCR-2 Environment Setup Script (using venv)
# This script creates a Python virtual environment and installs all required dependencies

set -e

echo "=== DeepSeek-OCR-2 Environment Setup (venv) ==="

cd /workspace


echo "Installing DeepSeek-OCR-2..."
git clone https://github.com/deepseek-ai/DeepSeek-OCR-2.git

# Create virtual environment
echo "Creating virtual environment 'deepseek-ocr2-venv'..."
python3 -m venv deepseek-ocr2-venv

# Activate the environment
echo "Activating environment..."
source deepseek-ocr2-venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install PyTorch with CUDA 12.1 support (compatible with CUDA 12.8)
echo "Installing PyTorch with CUDA support..."
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu121

# Install vLLM
echo "Installing vLLM..."
pip install vllm==0.8.5

# Install requirements from DeepSeek-OCR-2
echo "Installing DeepSeek-OCR-2 requirements..."
pip install transformers==4.46.3 tokenizers==0.20.3 PyMuPDF img2pdf einops easydict addict Pillow numpy

# Install flash-attn (may fail on some systems)
echo "Installing flash-attn (this may take a while)..."
pip install flash-attn==2.7.3 --no-build-isolation || echo "flash-attn installation failed, continuing without it"

echo ""
echo "=== Setup Complete ==="
echo "To activate the environment, run:"
echo "  source /workspace/deepseek-ocr2-venv/bin/activate"
echo ""
echo "To run inference, run:"
echo "  python run_ocr_inference.py"

