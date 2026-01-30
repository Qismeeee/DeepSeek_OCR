from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import torch
from PIL import Image
import io
import pdf2image
import os
from pathlib import Path
# from ocr_service import OCRService
from ocr_service_optimized import OCRServiceOptimized

app = FastAPI(title="DeepSeek OCR Service")

# sudo apt-get install -y poppler-utils
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ocr_service = OCRServiceOptimized(
    quantization="4bit",  # Disable quantization to avoid dtype issues
    use_torch_compile=False,  # Disable compile to avoid dtype issues
    use_flash_attention=False
)

BASE_DIR = Path(__file__).parent

@app.get("/", response_class=HTMLResponse)
async def read_root():
    frontend_path = BASE_DIR / "frontend.html"
    with open(frontend_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/api/ocr")
async def process_ocr(
    file: UploadFile = File(...),
    device: str = Form("cpu"),
    model: str = Form("deepseek-ocr"),
    output_format: str = Form("markdown")
):
    try:
        allowed_types = ["application/pdf", "image/png", "image/jpeg", "image/jpg"]
        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"File type not supported. Only PDF, PNG, JPG are allowed. Got: {file.content_type}"
            )
        
        if device not in ["cpu", "cuda"]:
            raise HTTPException(status_code=400, detail="Device must be 'cpu' or 'cuda'")
        
        if model not in ["deepseek-ocr", "deepseek-ocr-2"]:
            raise HTTPException(
                status_code=400,
                detail="Model must be 'deepseek-ocr' or 'deepseek-ocr-2'"
            )
        
        file_content = await file.read()
        
        if file.content_type == "application/pdf":
            result = await ocr_service.process_pdf(
                file_content, device=device, model=model, output_format=output_format
            )
        else:
            image = Image.open(io.BytesIO(file_content))
            result = await ocr_service.process_image(
                image, device=device, model=model, output_format=output_format
            )
        
        return JSONResponse(content={
            "success": True,
            "result": result,
            "format": output_format
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.get("/api/health")
async def health_check():
    return {"status": "ok", "device_available": torch.cuda.is_available()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, workers=1)

