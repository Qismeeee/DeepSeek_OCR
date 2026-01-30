# DeepSeek OCR Service
# python 3.12.9+

Service OCR sử dụng DeepSeek OCR và DeepSeek OCR v2 để chuyển đổi PDF và hình ảnh thành Markdown hoặc Text.

## Tính năng

- ✅ Hỗ trợ PDF, PNG, JPG
- ✅ Chọn device: CPU hoặc GPU (CUDA)
- ✅ Chọn model: DeepSeek OCR hoặc DeepSeek OCR v2
- ✅ Output format: Markdown hoặc Plain Text
- ✅ Giao diện web đẹp và dễ sử dụng
- ✅ Hỗ trợ drag & drop file

## Yêu cầu hệ thống

- Python 3.8+
- pip
- Poppler (cho PDF processing)

### Cài đặt Poppler

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install poppler-utils
```

**macOS:**
```bash
brew install poppler
```

**Windows:**
Tải từ: https://github.com/oschwartz10612/poppler-windows/releases/
Thêm vào PATH

## Cài đặt

1. Clone hoặc tải project về

2. Cài đặt dependencies:
```bash
cd DeepSeek_OCR
pip install -r requirements.txt
```

3. (Tùy chọn) Nếu muốn dùng GPU, cài đặt PyTorch với CUDA:
```bash
# Kiểm tra phiên bản CUDA của bạn trước
# Sau đó cài đặt PyTorch phù hợp từ https://pytorch.org/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Chạy ứng dụng

```bash
python app.py
```

Hoặc sử dụng uvicorn trực tiếp:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Sau đó mở trình duyệt và truy cập: `http://localhost:8000`

## Sử dụng

1. Mở trình duyệt và truy cập `http://localhost:8000`
2. Chọn file PDF, PNG hoặc JPG (có thể kéo thả)
3. Chọn device (CPU/GPU)
4. Chọn model (DeepSeek OCR/DeepSeek OCR v2)
5. Chọn output format (Markdown/Text)
6. Click "Xử lý OCR"
7. Xem kết quả và copy nếu cần

## API Endpoints

### POST /api/ocr
Xử lý OCR trên file upload

**Parameters:**
- `file`: File PDF, PNG hoặc JPG
- `device`: "cpu" hoặc "cuda"
- `model`: "deepseek-ocr" hoặc "deepseek-ocr-2"
- `output_format`: "markdown" hoặc "text"

**Response:**
```json
{
    "success": true,
    "result": "OCR result text...",
    "format": "markdown"
}
```

### GET /api/health
Health check endpoint

**Response:**
```json
{
    "status": "ok",
    "device_available": true
}
```

## Lưu ý

- Lần đầu chạy sẽ tải model từ HuggingFace (có thể mất vài phút)
- Model sẽ được cache lại cho lần sử dụng sau
- GPU sẽ tự động fallback về CPU nếu không có CUDA
- PDF lớn có thể mất nhiều thời gian xử lý

## Troubleshooting

**Lỗi "poppler not found":**
- Cài đặt poppler-utils theo hướng dẫn ở trên

**Lỗi CUDA:**
- Kiểm tra CUDA đã được cài đặt: `nvidia-smi`
- Cài đặt PyTorch với CUDA support

**Model không tải được:**
- Kiểm tra kết nối internet
- Model sẽ được tải từ HuggingFace lần đầu tiên

## Models

- [DeepSeek OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
- [DeepSeek OCR v2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2)
