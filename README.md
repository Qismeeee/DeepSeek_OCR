# DeepSeek-OCR-2 PDF to Markdown

This project uses [DeepSeek-OCR-2](https://github.com/deepseek-ai/DeepSeek-OCR-2) to convert PDF documents to Markdown format.

## ⚠️ Hardware Requirements

**Important:** DeepSeek-OCR-2 is a large vision-language model that requires significant GPU resources:

- **Minimum GPU VRAM:** 24GB (e.g., RTX 3090, RTX 4090, A100)
- **Recommended:** 40GB+ for batch processing
- **Current setup has:** GTX 1070 (8GB) - **insufficient for this model**

If you have limited GPU memory, consider:
1. Using a cloud GPU service (AWS, GCP, Lambda Labs, RunPod)
2. Using a smaller OCR model
3. Using CPU-only inference (very slow, ~10+ minutes per page)

## Project Structure

```
/workspace/
├── Bctc-hop-nhat-1901.pdf         # Input PDF file
├── run_ocr_transformers.py        # Transformers-based inference script
├── run_ocr_inference.py           # vLLM-based inference script (faster)
├── setup_env.sh                   # Conda environment setup
├── setup_venv.sh                  # Venv environment setup
├── DeepSeek-OCR-2/                # Cloned repository
│   └── DeepSeek-OCR2-master/
│       └── DeepSeek-OCR2-vllm/    # vLLM inference code
└── deepseek-ocr2-venv/            # Python virtual environment
```

## Quick Start

### 1. Environment Setup

```bash
# Create and activate virtual environment
python3 -m venv deepseek-ocr2-venv
source deepseek-ocr2-venv/bin/activate

# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install transformers==4.46.3 tokenizers==0.20.3 accelerate
pip install PyMuPDF img2pdf einops easydict addict matplotlib

# For vLLM (optional, requires compatible versions)
pip install vllm==0.8.5
```

### 2. Run Inference

**Option A: Using Transformers (recommended for testing)**

```bash
source deepseek-ocr2-venv/bin/activate
python run_ocr_transformers.py
```

**Option B: Using vLLM (faster, for production)**

```bash
source deepseek-ocr2-venv/bin/activate
python run_ocr_inference.py
```

## Configuration

Edit the scripts to change:

- `INPUT_PDF_PATH`: Path to your input PDF
- `OUTPUT_PATH`: Directory for output files
- `MAX_PAGES`: Number of pages to process
- `MODEL_NAME`: HuggingFace model ID

## Output Files

```
output_transformers/
├── Bctc-hop-nhat-1901.md          # Markdown output
└── images/                         # Extracted images (if any)
```

## Prompts

Two main prompts are supported:

1. **Document to Markdown with Layout Detection:**
   ```
   <image>\n<|grounding|>Convert the document to markdown.
   ```

2. **Free OCR (text only):**
   ```
   <image>\nFree OCR.
   ```

## Troubleshooting

### CUDA Out of Memory
The model requires ~24GB VRAM. If you see OOM errors:
- Use a GPU with more VRAM
- Try CPU-only inference (very slow)
- Consider using a smaller OCR model

### vLLM Import Errors
vLLM 0.8.5 requires specific transformers versions:
```bash
pip install transformers==4.46.3 tokenizers==0.20.3
```

### Resource Temporarily Unavailable
Set thread limits:
```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

## Alternative OCR Solutions

If DeepSeek-OCR-2 is too resource-intensive, consider:

1. **GOT-OCR2.0** - Smaller model, ~8GB VRAM
2. **PaddleOCR** - CPU-friendly, open source
3. **Tesseract** - Classic OCR, lightweight
4. **Azure Document Intelligence** - Cloud API
5. **Google Cloud Vision** - Cloud API

## References

- [DeepSeek-OCR-2 GitHub](https://github.com/deepseek-ai/DeepSeek-OCR-2)
- [DeepSeek-OCR-2 Paper](https://arxiv.org/abs/2601.20552)
- [HuggingFace Model](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)

## License

This project uses DeepSeek-OCR-2 which is licensed under Apache-2.0.
