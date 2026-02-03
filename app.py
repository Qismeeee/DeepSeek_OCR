import os
import sys
import io
import re
import time
import base64
import tempfile
from typing import Optional, List
from contextlib import asynccontextmanager
from fastapi.responses import FileResponse
# Add the vLLM module path
sys.path.insert(0, './DeepSeek-OCR-2/DeepSeek-OCR2-master/DeepSeek-OCR2-vllm')

# Set environment variables before importing vLLM
os.environ['VLLM_USE_V1'] = '0'
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

import fitz  # PyMuPDF
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Import OCR components
from config import PROMPT, MAX_CONCURRENCY, NUM_WORKERS
from deepseek_ocr2 import DeepseekOCR2ForCausalLM
from vllm.model_executor.models.registry import ModelRegistry
from vllm import LLM, SamplingParams
from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
from process.image_process import DeepseekOCR2Processor


from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles


  
# Configuration
MODEL_PATH = 'deepseek-ai/DeepSeek-OCR-2'
PDF_DPI = 200
ENABLE_CROP_MODE = True
MAX_PAGES_DEFAULT = 10

# Global model instance
llm = None
sampling_params = None


class OCRResponse(BaseModel):
    success: bool
    content: str = ""
    page_count: int = 0
    processing_time_ms: float = 0
    file_type: str = ""
    error_message: str = ""
    page_images: Optional[List[dict]] = None


class HealthResponse(BaseModel):
    status: str
    model: str
    gpu_name: str = ""
    gpu_memory_total: str = ""
    gpu_memory_used: str = ""


def get_gpu_info():
    """Get GPU information."""
    try:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            used_mem = torch.cuda.memory_allocated(0) / (1024**3)
            return gpu_name, f"{total_mem:.1f}GB", f"{used_mem:.1f}GB"
    except Exception:
        pass
    return "N/A", "N/A", "N/A"


def initialize_model():
    """Initialize the DeepSeek-OCR-2 model."""
    global llm, sampling_params
    
    print("🔷 Initializing DeepSeek-OCR-2 model...")
    
    # Register the model
    ModelRegistry.register_model("DeepseekOCR2ForCausalLM", DeepseekOCR2ForCausalLM)
    
    # Reduce concurrency for limited GPU memory
    reduced_concurrency = min(MAX_CONCURRENCY, 8)
    
    llm = LLM(
        model=MODEL_PATH,
        hf_overrides={"architectures": ["DeepseekOCR2ForCausalLM"]},
        block_size=256,
        enforce_eager=False,
        trust_remote_code=True,
        max_model_len=8192,
        swap_space=8,
        max_num_seqs=reduced_concurrency,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.92,
        disable_mm_preprocessor_cache=True
    )
    
    # Set up sampling parameters
    logits_processors = [
        NoRepeatNGramLogitsProcessor(
            ngram_size=16,
            window_size=200,
            whitelist_token_ids={128821, 128822}
        )
    ]
    
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=16384,
        logits_processors=logits_processors,
        skip_special_tokens=False,
        include_stop_str_in_output=True,
        repetition_penalty=1.02,
    )
    
    print("✅ Model initialized successfully!")
    return llm, sampling_params

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize model on startup."""
    initialize_model()
    yield
    # Cleanup
    global llm
    if llm:
        del llm
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
        

app = FastAPI(
    title="DeepSeek-OCR-2 API",
    description="OCR API using DeepSeek-OCR-2 model with vLLM",
    version="1.0.0",
    lifespan=lifespan
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse("static/favicon.ico")

def pdf_to_images(pdf_path: str, max_pages: int = None, dpi: int = PDF_DPI) -> List[Image.Image]:
    """Convert PDF pages to PIL Images."""
    images = []
    pdf_document = fitz.open(pdf_path)
    
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    
    total_pages = pdf_document.page_count
    if max_pages:
        total_pages = min(total_pages, max_pages)
    
    for page_num in range(total_pages):
        page = pdf_document[page_num]
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        Image.MAX_IMAGE_PIXELS = None
        
        img_data = pixmap.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        images.append(img)
    
    pdf_document.close()
    return images


def pdf_to_images_from_bytes(pdf_bytes: bytes, max_pages: int = None, dpi: int = PDF_DPI) -> List[Image.Image]:
    """Convert PDF bytes to PIL Images."""
    images = []
    pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
    
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    
    total_pages = pdf_document.page_count
    if max_pages:
        total_pages = min(total_pages, max_pages)
    
    for page_num in range(total_pages):
        page = pdf_document[page_num]
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        Image.MAX_IMAGE_PIXELS = None
        
        img_data = pixmap.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        images.append(img)
    
    pdf_document.close()
    return images


def image_to_base64(img: Image.Image, format: str = "PNG") -> str:
    """Convert PIL Image to base64 string."""
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def process_single_image(args):
    """Process a single image for batch processing."""
    image, prompt = args
    cache_item = {
        "prompt": prompt,
        "multi_modal_data": {
            "image": DeepseekOCR2Processor().tokenize_with_images(
                images=[image], bos=True, eos=True, cropping=ENABLE_CROP_MODE
            )
        },
    }
    return cache_item


def re_match(text):
    """Extract reference patterns from OCR output."""
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)
    
    matches_image = []
    matches_other = []
    for a_match in matches:
        if '<|ref|>image<|/ref|>' in a_match[0]:
            matches_image.append(a_match[0])
        else:
            matches_other.append(a_match[0])
    return matches, matches_image, matches_other


def clean_ocr_output(content: str) -> str:
    """Clean OCR output by removing detection markers."""
    # Remove detection markers but keep the text
    _, matches_images, matches_other = re_match(content)
    
    # Remove image references
    for match in matches_images:
        content = content.replace(match, '')
    
    # Remove other detection markers
    for match in matches_other:
        content = content.replace(match, '')
    
    # Clean up special tokens
    content = content.replace('<｜end▁of▁sentence｜>', '')
    content = content.replace('\\coloneqq', ':=')
    content = content.replace('\\eqqcolon', '=:')
    
    # Clean up excessive newlines
    while '\n\n\n' in content:
        content = content.replace('\n\n\n', '\n\n')
    
    return content.strip()


def run_ocr(images: List[Image.Image], task: str = "markdown") -> tuple[str, float]:
    """Run OCR on a list of images."""
    global llm, sampling_params
    
    if llm is None:
        raise RuntimeError("Model not initialized")
    
    # Select prompt based on task
    if task == "free_ocr":
        prompt = '<image>\nFree OCR.'
    elif task == "banking":
        prompt = '<image>\n<|grounding|>Convert the Vietnamese banking/financial document to markdown. Extract all text, tables, and numbers accurately.'
    elif task == "table":
        prompt = '<image>\n<|grounding|>Extract all tables from this document to markdown format.'
    else:  # markdown (default)
        prompt = PROMPT
    
    start_time = time.time()
    
    # Process images
    with ThreadPoolExecutor(max_workers=min(NUM_WORKERS, 8)) as executor:
        batch_inputs = list(executor.map(
            process_single_image, 
            [(img, prompt) for img in images]
        ))
    
    # Run inference
    outputs_list = llm.generate(batch_inputs, sampling_params=sampling_params)
    
    processing_time = (time.time() - start_time) * 1000  # ms
    
    # Process outputs
    all_content = []
    for page_idx, output in enumerate(outputs_list):
        content = output.outputs[0].text
        
        # Remove EOS token
        if '<｜end▁of▁sentence｜>' in content:
            content = content.replace('<｜end▁of▁sentence｜>', '')
        
        # Clean the output
        content = clean_ocr_output(content)
        
        all_content.append(content)
    
    # Join pages with separator
    full_content = "\n\n---\n\n".join(all_content)
    
    return full_content, processing_time


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    gpu_name, gpu_total, gpu_used = get_gpu_info()
    
    return HealthResponse(
        status="healthy" if llm is not None else "initializing",
        model=MODEL_PATH,
        gpu_name=gpu_name,
        gpu_memory_total=gpu_total,
        gpu_memory_used=gpu_used
    )

@app.post("/ocr/upload-with-preview", response_model=OCRResponse)
async def ocr_upload_with_preview(
    file: UploadFile = File(...),
    task: str = Form(default="markdown"),
    max_pages: int = Form(default=MAX_PAGES_DEFAULT),
):
    """
    Upload a file, perform OCR, and return page images for preview.
    
    Args:
        file: PDF or image file
        task: OCR task type (markdown, free_ocr, banking, table)
        max_pages: Maximum pages to process for PDFs
    """
    try:
        # Read file content
        file_content = await file.read()
        filename = file.filename.lower()
        
        # Determine file type and convert to images
        if filename.endswith('.pdf'):
            file_type = "pdf"
            images = pdf_to_images_from_bytes(file_content, max_pages=max_pages)
        elif filename.endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff')):
            file_type = "image"
            img = Image.open(io.BytesIO(file_content))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            images = [img]
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        if not images:
            raise HTTPException(status_code=400, detail="No images extracted from file")
        
        # Create preview images (lower resolution for faster transfer)
        page_images = []
        for idx, img in enumerate(images):
            # Resize for preview (max 1200px width)
            preview_img = img.copy()
            if preview_img.width > 1200:
                ratio = 1200 / preview_img.width
                new_size = (1200, int(preview_img.height * ratio))
                preview_img = preview_img.resize(new_size, Image.Resampling.LANCZOS)
            
            img_base64 = image_to_base64(preview_img, "JPEG")
            page_images.append({
                "page": idx + 1,
                "image": f"data:image/jpeg;base64,{img_base64}"
            })
        
        # Run OCR
        content, processing_time = run_ocr(images, task)
        
        return OCRResponse(
            success=True,
            content=content,
            page_count=len(images),
            processing_time_ms=processing_time,
            file_type=file_type,
            page_images=page_images
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return OCRResponse(
            success=False,
            error_message=str(e)
        )


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "DeepSeek-OCR-2 API",
        "docs": "/docs",
        "health": "/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, workers=4)

