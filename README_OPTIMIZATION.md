# Hướng Dẫn Sử Dụng Model Compression cho DeepSeek OCR

## Tổng Quan

Tài liệu này hướng dẫn cách sử dụng các phương pháp nén model để tăng tốc độ inference cho DeepSeek OCR service.

## Cài Đặt

### Dependencies Cơ Bản
```bash
pip install -r requirements.txt
```

### Dependencies Cho Quantization (Tùy chọn)
Để sử dụng 8-bit hoặc 4-bit quantization, cần cài đặt `bitsandbytes`:
```bash
pip install bitsandbytes
```

**Lưu ý**: Quantization chỉ hoạt động trên CUDA (NVIDIA GPU). Không hỗ trợ CPU.

## Các Phương Pháp Nén Model

### 1. Quantization (Lượng Tử Hóa)

#### 8-bit Quantization
- **Giảm memory**: ~4x
- **Tăng tốc**: 2-4x
- **Độ chính xác**: Giảm nhẹ (< 1%)

```python
from ocr_service_optimized import OCRServiceOptimized

service = OCRServiceOptimized(
    quantization="8bit",
    use_torch_compile=False
)
```

#### 4-bit Quantization
- **Giảm memory**: ~8x
- **Tăng tốc**: 3-5x
- **Độ chính xác**: Có thể giảm đáng kể hơn

```python
service = OCRServiceOptimized(
    quantization="4bit",
    use_torch_compile=False
)
```

### 2. Torch Compile Optimization

`torch.compile()` là tính năng của PyTorch 2.0+ để tối ưu hóa model:
- **Tăng tốc**: 1.5-3x
- **Không giảm độ chính xác**
- **Hoạt động trên cả CPU và GPU**

```python
service = OCRServiceOptimized(
    quantization=None,
    use_torch_compile=True,
    compile_mode="reduce-overhead"  # Options: "reduce-overhead", "max-autotune", "default"
)
```

### 3. Kết Hợp Nhiều Optimization

Để đạt hiệu quả tối đa, có thể kết hợp quantization và torch.compile:

```python
service = OCRServiceOptimized(
    quantization="8bit",        # 8-bit quantization
    use_torch_compile=True,     # + torch.compile()
    compile_mode="reduce-overhead"
)
```

## Ví Dụ Sử Dụng

### Ví Dụ 1: Xử Lý Image với 8-bit Quantization

```python
import asyncio
from PIL import Image
from ocr_service_optimized import OCRServiceOptimized

async def main():
    # Tạo service với 8-bit quantization
    service = OCRServiceOptimized(
        quantization="8bit",
        use_torch_compile=True
    )
    
    # Load image
    image = Image.open("path/to/image.jpg")
    
    # Xử lý
    result = await service.process_image(
        image,
        device="cuda",
        output_format="markdown"
    )
    
    print(result)
    
    # Kiểm tra memory usage
    memory_info = service.get_memory_info()
    print(f"Memory info: {memory_info}")

asyncio.run(main())
```

### Ví Dụ 2: Xử Lý PDF với Optimization

```python
async def process_pdf():
    service = OCRServiceOptimized(
        quantization="8bit",
        use_torch_compile=True
    )
    
    # Đọc PDF
    with open("document.pdf", "rb") as f:
        pdf_content = f.read()
    
    # Xử lý
    result = await service.process_pdf(
        pdf_content,
        device="cuda",
        output_format="markdown"
    )
    
    # Lưu kết quả
    with open("output.md", "w", encoding="utf-8") as f:
        f.write(result)

asyncio.run(process_pdf())
```

## Benchmarking

Sử dụng script `benchmark_compression.py` để so sánh hiệu năng:

```bash
cd DeepSeek_OCR
python benchmark_compression.py
```

Script sẽ:
1. Test các cấu hình khác nhau
2. Đo thời gian inference
3. Đo memory usage
4. Tính toán speedup so với baseline

## So Sánh Hiệu Năng

Dựa trên nghiên cứu, các phương pháp có hiệu quả như sau:

| Phương Pháp | Giảm Memory | Tăng Tốc | Độ Chính Xác |
|------------|-------------|----------|--------------|
| Baseline | - | 1x | 100% |
| torch.compile() | ~0% | 1.5-3x | 100% |
| 8-bit Quantization | ~75% | 2-4x | ~99% |
| 4-bit Quantization | ~87.5% | 3-5x | ~95-98% |
| 8-bit + compile | ~75% | 3-5x | ~99% |

## Khuyến Nghị

### Cho Production:
1. **Ưu tiên**: 8-bit quantization + torch.compile()
   - Cân bằng tốt giữa tốc độ và độ chính xác
   - Giảm memory đáng kể

2. **Nếu cần giảm memory nhiều**: 4-bit quantization
   - Chấp nhận giảm độ chính xác một chút

### Cho Development:
- Sử dụng torch.compile() để test nhanh
- Không cần quantization nếu không có vấn đề về memory

## Troubleshooting

### Lỗi: "bitsandbytes not installed"
```bash
pip install bitsandbytes
```

### Lỗi: "CUDA not available"
- Quantization chỉ hoạt động trên CUDA
- Trên CPU, chỉ có thể dùng torch.compile()

### Lỗi: "torch.compile() failed"
- Đây là warning, không phải error
- Model vẫn hoạt động bình thường, chỉ không có optimization từ compile

### Memory vẫn cao sau khi quantization
- Kiểm tra xem có models khác đang load không
- Restart service để clear cache
- Sử dụng 4-bit thay vì 8-bit

## Tài Liệu Tham Khảo

- Xem `MODEL_COMPRESSION_RESEARCH.md` để biết chi tiết về các phương pháp
- Xem `usage_example_optimized.py` để có thêm ví dụ
- [bitsandbytes Documentation](https://github.com/TimDettmers/bitsandbytes)
- [PyTorch Compile Tutorial](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)

## Migration từ OCRService

Để migrate từ `OCRService` sang `OCRServiceOptimized`:

```python
# Trước
from ocr_service import OCRService
service = OCRService()

# Sau (không có optimization)
from ocr_service_optimized import OCRServiceOptimized
service = OCRServiceOptimized(
    quantization=None,
    use_torch_compile=False
)

# Sau (có optimization)
service = OCRServiceOptimized(
    quantization="8bit",
    use_torch_compile=True
)
```

API giống nhau, chỉ khác cách khởi tạo service.

