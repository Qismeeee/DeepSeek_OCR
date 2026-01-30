# Nghiên Cứu Phương Pháp Nén Model để Tăng Tốc Inference

## Tổng Quan

Tài liệu này tổng hợp các phương pháp nén model có thể áp dụng cho DeepSeek OCR để cải thiện tốc độ inference.

## 1. Quantization (Lượng Tử Hóa)

### 1.1. 8-bit Quantization (INT8)
- **Giảm kích thước**: ~4x
- **Tăng tốc**: 2-4x so với float32
- **Giảm băng thông bộ nhớ**: ~4x
- **Độ chính xác**: Giảm nhẹ (< 1%)

**Công cụ**: `bitsandbytes` library
- Hỗ trợ quantization tự động với transformers
- Tương thích với CUDA
- Dễ tích hợp vào code hiện tại

### 1.2. 4-bit Quantization (INT4)
- **Giảm kích thước**: ~8x
- **Tăng tốc**: 3-5x so với float32
- **Độ chính xác**: Có thể giảm đáng kể hơn INT8

**Công cụ**: `bitsandbytes` với `load_in_4bit=True`

### 1.3. Float16/BFloat16 Quantization
- **Giảm kích thước**: ~2x
- **Tăng tốc**: 1.5-2x so với float32
- **Độ chính xác**: Gần như không giảm
- **Hiện tại**: Đã sử dụng bfloat16 trên CUDA

## 2. Torch Compile Optimization

### 2.1. `torch.compile()` (PyTorch 2.0+)
- **Tăng tốc**: 1.5-3x
- **Cơ chế**: 
  - Graph optimization
  - Kernel fusion
  - Automatic mixed precision
- **Tương thích**: PyTorch 2.3.1 (đã có trong requirements)

### 2.2. Các Mode:
- `mode="reduce-overhead"`: Tối ưu cho latency
- `mode="max-autotune"`: Tối ưu tối đa (compile chậm hơn)
- `mode="default"`: Cân bằng

## 3. TensorRT (NVIDIA GPU Only)

### 3.1. Ưu điểm
- **Tăng tốc**: 2-4x so với PyTorch native
- **Tối ưu**: 
  - Precision calibration (FP32 → FP16/INT8)
  - Layer & tensor fusion
  - Kernel auto-tuning
  - Dynamic tensor memory
  - Multiple stream execution

### 3.2. Nhược điểm
- Chỉ hỗ trợ NVIDIA GPU
- Cần convert model sang TensorRT format
- Setup phức tạp hơn

## 4. Model Optimization Techniques

### 4.1. Flash Attention 2
- **Hiện tại**: Đã sử dụng (`_attn_implementation='flash_attention_2'`)
- **Lợi ích**: Giảm memory footprint và tăng tốc attention

### 4.2. Gradient Checkpointing
- Giảm memory usage trong training
- Không áp dụng cho inference

### 4.3. Model Caching
- **Hiện tại**: Đã implement caching models
- **Cải thiện**: Có thể thêm model warming/preloading

## 5. Inference-Specific Optimizations

### 5.1. Batch Processing
- Xử lý nhiều images cùng lúc
- Tận dụng GPU parallelism tốt hơn

### 5.2. Image Preprocessing Optimization
- Resize images trước khi inference
- Sử dụng `base_size` và `image_size` hợp lý (đã có)

### 5.3. Async Processing
- **Hiện tại**: Đã sử dụng async/await
- **Cải thiện**: Có thể thêm batching và parallel processing

## 6. Khuyến Nghị Triển Khai

### Priority 1: Dễ triển khai, hiệu quả cao
1. **8-bit Quantization với bitsandbytes**
   - Dễ tích hợp
   - Giảm memory và tăng tốc đáng kể
   - Tương thích tốt với transformers

2. **torch.compile()**
   - Đơn giản, chỉ cần wrap model
   - Tăng tốc tốt với PyTorch 2.0+

### Priority 2: Cần setup thêm
3. **4-bit Quantization**
   - Nếu cần giảm memory nhiều hơn
   - Có thể giảm độ chính xác

4. **TensorRT**
   - Chỉ nếu có NVIDIA GPU
   - Cần setup và testing kỹ

### Priority 3: Tối ưu bổ sung
5. **Batch Processing**
   - Cải thiện throughput
   - Cần refactor code

6. **Model Warming**
   - Preload models khi khởi động service
   - Giảm latency cho request đầu tiên

## 7. Benchmarking

Nên benchmark các phương pháp với:
- Dataset thực tế
- Đo memory usage
- Đo inference time
- Đo độ chính xác (accuracy)

## 8. Tài Liệu Tham Khảo

- [DeepSeek OCR Architecture](https://viblo.asia/p/tong-quan-chuyen-sau-ve-deepseekocr-deepseek-ocr-OQJwzzjx4MP)
- [Quantization với PyTorch](https://viblo.asia/p/quantization-voi-pytorch-phan-1-3Q75wv6GlWb)
- [TensorRT Optimization](https://viblo.asia/p/use-tensorrt-to-faster-inference-and-lower-latency-for-deeplearning-model-OeVKBBJMKkW)
- [bitsandbytes Documentation](https://github.com/TimDettmers/bitsandbytes)
- [PyTorch Compile](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)

