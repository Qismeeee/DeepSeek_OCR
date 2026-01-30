"""
Script để benchmark các phương pháp nén model
So sánh hiệu năng giữa các cấu hình khác nhau
"""
import asyncio
import time
import torch
from PIL import Image
import os
from ocr_service import OCRService
from ocr_service_optimized import OCRServiceOptimized

async def benchmark_config(service, config_name, image_path, device="cuda"):
    """Benchmark một cấu hình cụ thể"""
    print(f"\n{'='*60}")
    print(f"Testing: {config_name}")
    print(f"{'='*60}")
    
    # Load image
    image = Image.open(image_path)
    
    # Warmup run (không tính vào benchmark)
    print("Warming up...")
    try:
        await service.process_image(image, device=device)
    except Exception as e:
        print(f"Warning: Warmup failed: {e}")
        return None
    
    # Clear cache nếu có CUDA
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # Benchmark runs
    num_runs = 3
    times = []
    memory_before = None
    memory_after = None
    
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        memory_before = torch.cuda.memory_allocated() / 1024**3  # GB
    
    for i in range(num_runs):
        start = time.time()
        try:
            result = await service.process_image(image, device=device)
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.time() - start
            times.append(elapsed)
            print(f"  Run {i+1}: {elapsed:.2f}s")
        except Exception as e:
            print(f"  Run {i+1} failed: {e}")
            return None
    
    if device == "cuda" and torch.cuda.is_available():
        memory_after = torch.cuda.memory_allocated() / 1024**3  # GB
        peak_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
    
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    
    results = {
        "config": config_name,
        "avg_time": avg_time,
        "min_time": min_time,
        "max_time": max_time,
        "times": times
    }
    
    if device == "cuda" and torch.cuda.is_available():
        results["memory_used"] = memory_after - memory_before if memory_before else None
        results["peak_memory"] = peak_memory
    
    # Get memory info nếu service hỗ trợ
    if hasattr(service, 'get_memory_info'):
        results["service_info"] = service.get_memory_info()
    
    return results

async def main():
    """Chạy benchmark cho tất cả các cấu hình"""
    # Kiểm tra device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cpu":
        print("Warning: CUDA not available. Quantization requires CUDA.")
        print("Some optimizations may not work on CPU.")
    
    # Tìm test image
    test_image = None
    possible_paths = [
        "output/temp_page_1.jpg",
        "../output/temp_page_1.jpg",
        "test_image.jpg"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            test_image = path
            break
    
    if not test_image:
        print("Error: No test image found. Please provide a test image path.")
        return
    
    print(f"Using test image: {test_image}")
    
    # Danh sách các cấu hình để test
    configs = [
        {
            "name": "Baseline (Original)",
            "service": OCRService(),
            "description": "Không có optimization"
        },
        {
            "name": "torch.compile() only",
            "service": OCRServiceOptimized(
                quantization=None,
                use_torch_compile=True,
                compile_mode="reduce-overhead"
            ),
            "description": "Chỉ sử dụng torch.compile()"
        }
    ]
    
    # Thêm quantization configs nếu có CUDA
    if device == "cuda" and torch.cuda.is_available():
        configs.extend([
            {
                "name": "8-bit Quantization",
                "service": OCRServiceOptimized(
                    quantization="8bit",
                    use_torch_compile=False
                ),
                "description": "8-bit quantization với bitsandbytes"
            },
            {
                "name": "8-bit + torch.compile()",
                "service": OCRServiceOptimized(
                    quantization="8bit",
                    use_torch_compile=True,
                    compile_mode="reduce-overhead"
                ),
                "description": "Kết hợp 8-bit quantization và torch.compile()"
            },
            {
                "name": "4-bit Quantization",
                "service": OCRServiceOptimized(
                    quantization="4bit",
                    use_torch_compile=False
                ),
                "description": "4-bit quantization với bitsandbytes"
            }
        ])
    
    # Chạy benchmark cho từng config
    all_results = []
    for config in configs:
        try:
            result = await benchmark_config(
                config["service"],
                config["name"],
                test_image,
                device=device
            )
            if result:
                result["description"] = config["description"]
                all_results.append(result)
        except Exception as e:
            print(f"Error testing {config['name']}: {e}")
            import traceback
            traceback.print_exc()
    
    # In kết quả tổng hợp
    print(f"\n{'='*60}")
    print("BENCHMARK RESULTS SUMMARY")
    print(f"{'='*60}\n")
    
    if not all_results:
        print("No results to display.")
        return
    
    # Tìm baseline để so sánh
    baseline = None
    for r in all_results:
        if "Baseline" in r["config"]:
            baseline = r
            break
    
    print(f"{'Configuration':<30} {'Avg Time (s)':<15} {'Speedup':<15} {'Memory (GB)':<15}")
    print("-" * 75)
    
    for result in all_results:
        config_name = result["config"]
        avg_time = result["avg_time"]
        
        speedup = ""
        if baseline:
            speedup_val = baseline["avg_time"] / avg_time
            speedup = f"{speedup_val:.2f}x"
        
        memory = ""
        if "memory_used" in result and result["memory_used"]:
            memory = f"{result['memory_used']:.2f}"
        
        print(f"{config_name:<30} {avg_time:<15.2f} {speedup:<15} {memory:<15}")
    
    # So sánh chi tiết
    if baseline:
        print(f"\n{'='*60}")
        print("DETAILED COMPARISON vs Baseline")
        print(f"{'='*60}\n")
        
        for result in all_results:
            if result == baseline:
                continue
            
            speedup = baseline["avg_time"] / result["avg_time"]
            memory_reduction = ""
            if "memory_used" in result and result["memory_used"] and "memory_used" in baseline and baseline["memory_used"]:
                reduction = (1 - result["memory_used"] / baseline["memory_used"]) * 100
                memory_reduction = f" ({reduction:.1f}% reduction)"
            
            print(f"{result['config']}:")
            print(f"  Speedup: {speedup:.2f}x")
            if memory_reduction:
                print(f"  Memory: {memory_reduction}")
            print()

if __name__ == "__main__":
    asyncio.run(main())

