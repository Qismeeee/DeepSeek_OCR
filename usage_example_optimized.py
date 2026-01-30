"""
Ví dụ sử dụng OCRServiceOptimized với các tùy chọn nén model
"""
import asyncio
from PIL import Image
from ocr_service_optimized import OCRServiceOptimized

async def example_basic():
    """Ví dụ cơ bản - không có optimization"""
    print("Example 1: Basic usage (no optimization)")
    service = OCRServiceOptimized(
        quantization=None,
        use_torch_compile=False
    )
    
    # Load và xử lý image
    image = Image.open("path/to/your/image.jpg")
    result = await service.process_image(image, device="cuda", output_format="markdown")
    print(result[:200])  # Print first 200 chars

async def example_torch_compile():
    """Ví dụ sử dụng torch.compile()"""
    print("Example 2: Using torch.compile()")
    service = OCRServiceOptimized(
        quantization=None,
        use_torch_compile=True,
        compile_mode="reduce-overhead"  # Options: "reduce-overhead", "max-autotune", "default"
    )
    
    image = Image.open("path/to/your/image.jpg")
    result = await service.process_image(image, device="cuda")
    print("Result length:", len(result))

async def example_8bit_quantization():
    """Ví dụ sử dụng 8-bit quantization"""
    print("Example 3: Using 8-bit quantization")
    # Cần cài đặt: pip install bitsandbytes
    service = OCRServiceOptimized(
        quantization="8bit",  # Giảm memory ~4x, tăng tốc 2-4x
        use_torch_compile=False
    )
    
    image = Image.open("path/to/your/image.jpg")
    result = await service.process_image(image, device="cuda")
    
    # Kiểm tra memory usage
    memory_info = service.get_memory_info()
    print("Memory info:", memory_info)

async def example_4bit_quantization():
    """Ví dụ sử dụng 4-bit quantization"""
    print("Example 4: Using 4-bit quantization")
    # Cần cài đặt: pip install bitsandbytes
    service = OCRServiceOptimized(
        quantization="4bit",  # Giảm memory ~8x, có thể giảm độ chính xác
        use_torch_compile=False
    )
    
    image = Image.open("path/to/your/image.jpg")
    result = await service.process_image(image, device="cuda")

async def example_combined_optimization():
    """Ví dụ kết hợp nhiều optimization"""
    print("Example 5: Combined optimizations")
    service = OCRServiceOptimized(
        quantization="8bit",  # 8-bit quantization
        use_torch_compile=True,  # + torch.compile()
        compile_mode="reduce-overhead"
    )
    
    image = Image.open("path/to/your/image.jpg")
    result = await service.process_image(image, device="cuda")
    
    memory_info = service.get_memory_info()
    print("Memory info:", memory_info)

async def example_pdf_processing():
    """Ví dụ xử lý PDF với optimization"""
    print("Example 6: PDF processing with optimization")
    service = OCRServiceOptimized(
        quantization="8bit",
        use_torch_compile=True
    )
    
    # Đọc PDF file
    with open("/teamspace/studios/this_studio/LUONG+SONG+HONG+T5.pdf", "rb") as f:
        pdf_content = f.read()
    
    # Xử lý PDF
    result = await service.process_pdf(
        pdf_content,
        device="cuda",
        output_format="markdown"
    )
    
    # Lưu kết quả
    with open("output.md", "w", encoding="utf-8") as f:
        f.write(result)
    
    print(f"Processed PDF, output length: {len(result)} characters")

async def example_comparison():
    """So sánh hiệu năng giữa các cấu hình"""
    import time
    
    image = Image.open("path/to/your/image.jpg")
    
    configs = [
        ("Baseline", OCRServiceOptimized(quantization=None, use_torch_compile=False)),
        ("torch.compile", OCRServiceOptimized(quantization=None, use_torch_compile=True)),
        ("8-bit", OCRServiceOptimized(quantization="8bit", use_torch_compile=False)),
        ("8-bit + compile", OCRServiceOptimized(quantization="8bit", use_torch_compile=True)),
    ]
    
    results = []
    for name, service in configs:
        start = time.time()
        result = await service.process_image(image, device="cuda")
        elapsed = time.time() - start
        results.append((name, elapsed, len(result)))
        print(f"{name}: {elapsed:.2f}s, output length: {len(result)}")
    
    # So sánh
    baseline_time = results[0][1]
    print("\nSpeedup comparison:")
    for name, elapsed, _ in results:
        speedup = baseline_time / elapsed
        print(f"  {name}: {speedup:.2f}x")

if __name__ == "__main__":
    # Chạy một trong các ví dụ
    # asyncio.run(example_basic())
    # asyncio.run(example_torch_compile())
    # asyncio.run(example_8bit_quantization())
    # asyncio.run(example_combined_optimization())
    asyncio.run(example_pdf_processing())
    # asyncio.run(example_comparison())
    
    print("Uncomment one of the examples above to run it")

