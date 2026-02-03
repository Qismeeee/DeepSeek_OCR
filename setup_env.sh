#!/bin/bash

# DeepSeek-OCR-2 Environment Setup Script
# This script creates a conda environment and installs all required dependencies

set -e

echo "=== DeepSeek-OCR-2 Environment Setup ==="

# Create conda environment with Python 3.12.9 (as specified in the official repo)
echo "Creating conda environment 'deepseek-ocr2' with Python 3.12.9..."
conda create -n deepseek-ocr2 python=3.12.9 -y

# Activate the environment
echo "Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate deepseek-ocr2

# Install PyTorch with CUDA 11.8 support
echo "Installing PyTorch with CUDA 11.8..."
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118

# Download vLLM wheel for CUDA 11.8
echo "Downloading vLLM 0.8.5 wheel for CUDA 11.8..."
cd /workspace
if [ ! -f "vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl" ]; then
    wget https://github.com/vllm-project/vllm/releases/download/v0.8.5/vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl
fi

# Install vLLM
echo "Installing vLLM..."
pip install vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl

# Install requirements from DeepSeek-OCR-2
echo "Installing DeepSeek-OCR-2 requirements..."
pip install -r /workspace/DeepSeek-OCR-2/requirements.txt

# Install flash-attn
echo "Installing flash-attn..."
pip install flash-attn==2.7.3 --no-build-isolation

echo ""
echo "=== Setup Complete ==="
echo "To activate the environment, run:"
echo "  conda activate deepseek-ocr2"
echo ""
echo "To run inference, run:"
echo "  cd /workspace"
echo "  python run_ocr_inference.py"

