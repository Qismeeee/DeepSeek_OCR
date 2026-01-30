import torch
from transformers import AutoProcessor, AutoTokenizer, AutoModel, BitsAndBytesConfig
from PIL import Image
import pdf2image
import io
import asyncio
import tempfile
import os
import shutil
from typing import Optional, Literal
from tqdm import tqdm

os.environ["UNSLOTH_WARN_UNINITIALIZED"] = '0'

class OCRServiceOptimized:
    """
    OCR Service với các tối ưu hóa nén model:
    - 8-bit/4-bit Quantization (bitsandbytes)
    - torch.compile() optimization
    - Better memory management
    """
    def __init__(
        self,
        quantization: Optional[Literal["8bit", "4bit"]] = None,
        use_torch_compile: bool = True,
        compile_mode: str = "reduce-overhead",
        use_flash_attention: bool = False
    ):
        """
        Args:
            quantization: "8bit" hoặc "4bit" để sử dụng quantization, None để tắt
            use_torch_compile: Sử dụng torch.compile() để tối ưu
            compile_mode: Mode cho torch.compile() - "reduce-overhead", "max-autotune", hoặc "default"
            use_flash_attention: Sử dụng Flash Attention 2 (yêu cầu cài flash-attn package)
        """
        self.models = {}
        self.processors = {}
        self.tokenizers = {}
        self.quantization = quantization
        self.use_torch_compile = use_torch_compile
        self.compile_mode = compile_mode
        self.use_flash_attention = use_flash_attention
        
        # Kiểm tra flash attention
        if use_flash_attention:
            try:
                import flash_attn
                self.flash_attention_available = True
                print("Flash Attention 2 enabled")
            except ImportError:
                self.flash_attention_available = False
                self.use_flash_attention = False
                print("Warning: flash-attn not installed. Falling back to eager attention.")
                print("Install with: pip install flash-attn --no-build-isolation")
        else:
            self.flash_attention_available = False
        
        # Kiểm tra bitsandbytes nếu cần quantization
        if quantization:
            try:
                import bitsandbytes as bnb
                self.bitsandbytes_available = True
                print(f"bitsandbytes available - {quantization} quantization enabled")
            except ImportError:
                raise ImportError("bitsandbytes not installed. Install with: pip install bitsandbytes")
    
    def _get_device(self, device: str) -> str:
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            return "cpu"
        return device
    
    def _apply_quantization_config(self, device: str):
        """Tạo BitsAndBytesConfig cho quantization"""
        if not self.quantization or not self.bitsandbytes_available:
            return None
        
        if device != "cuda" or not torch.cuda.is_available():
            print("Quantization chỉ hỗ trợ CUDA, bỏ qua quantization")
            return None
        
        if self.quantization == "8bit":
            print("Creating 8-bit quantization config...")
            config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
            )
            return config
            
        elif self.quantization == "4bit":
            print("Creating 4-bit quantization config...")
            config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float32,  # Use float32 for compute
                bnb_4bit_quant_type="nf4",  # Normal Float 4
                bnb_4bit_use_double_quant=True,  # Nested quantization for better compression
            )
            return config
            
        return None
    
    async def _load_model(self, model_name: str, device: str):
        if model_name in self.models:
            return self.models[model_name], self.processors[model_name], self.tokenizers[model_name]
        
        model_map = {
            "deepseek-ocr": "deepseek-ai/DeepSeek-OCR",
            "deepseek-ocr-2": "deepseek-ai/DeepSeek-OCR-2"
        }
        
        model_id = model_map.get(model_name)
        if not model_id:
            raise ValueError(f"Unknown model: {model_name}")
        
        quantization_config = self._apply_quantization_config(device)
        quantization_str = f" with {self.quantization} quantization" if quantization_config else ""
        compile_str = f" with torch.compile({self.compile_mode})" if self.use_torch_compile else ""
        
        print(f"Loading model {model_id} on {device}{quantization_str}{compile_str}...")
        
        loop = asyncio.get_event_loop()
        
        def load():
            processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            
            # Chọn attention implementation
            attn_implementation = 'flash_attention_2' if self.use_flash_attention else 'eager'
            
            # Load model với quantization nếu được bật
            if quantization_config:
                # Sử dụng BitsAndBytesConfig để load quantized model
                try:
                    print(f"Loading model with {self.quantization} quantization using BitsAndBytesConfig...")
                    model = AutoModel.from_pretrained(
                        model_id,
                        quantization_config=quantization_config,  # Use BitsAndBytesConfig
                        device_map="auto",  # Automatically distribute model across devices
                        attn_implementation=attn_implementation,
                        trust_remote_code=True,
                        use_safetensors=True,
                        torch_dtype=torch.float32,  # Base dtype before quantization
                    )
                    model = model.eval()
                    print(f"✅ Model loaded successfully with {self.quantization} quantization")
                    print(f"   Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'N/A'}")
                    
                except Exception as e:
                    print(f"❌ Quantization failed: {e}")
                    import traceback
                    traceback.print_exc()
                    raise RuntimeError(f"Failed to load quantized model: {e}")
                    
            else:
                # Load model không quantization
                print("Loading model without quantization...")
                model = AutoModel.from_pretrained(
                    model_id,
                    attn_implementation=attn_implementation,
                    trust_remote_code=True,
                    use_safetensors=True,
                    torch_dtype=torch.float32  # Use float32 to avoid dtype mismatch
                )
                
                # Set device sau khi load
                model = model.eval().to(device)
                print(f"✅ Model loaded successfully on {device} with float32")
            
            # Force all model parameters to same dtype to avoid mixed dtype issues
            if not quantization_config:
                # Only do this for non-quantized models
                target_dtype = torch.float32
                for param in model.parameters():
                    if param.dtype != target_dtype:
                        param.data = param.data.to(target_dtype)
                print(f"All model parameters converted to {target_dtype}")
            
            # Áp dụng torch.compile() nếu được bật
            # NOTE: Disabled for now as it may cause dtype issues
            if self.use_torch_compile and hasattr(torch, 'compile'):
                try:
                    print(f"Warning: torch.compile() is experimental and may cause dtype issues")
                    print(f"Compiling model with mode={self.compile_mode}...")
                    model = torch.compile(model, mode=self.compile_mode)
                    print("Model compilation completed")
                except Exception as e:
                    print(f"Warning: torch.compile() failed: {e}. Continuing without compilation.")
            
            return processor, tokenizer, model
        
        processor, tokenizer, model = await loop.run_in_executor(None, load)
        
        self.models[model_name] = model
        self.processors[model_name] = processor
        self.tokenizers[model_name] = tokenizer
        
        return model, processor, tokenizer
    
    async def _process_image_ocr(self, image: Image.Image, device: str, model_name: str) -> str:
        device = self._get_device(device)
        model, processor, tokenizer = await self._load_model(model_name, device)
        
        loop = asyncio.get_event_loop()
        
        def run_inference():
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                image_path = tmp_file.name
                image.save(image_path, 'PNG')
            
            try:
                output_dir = tempfile.mkdtemp()
                output_path = os.path.join(output_dir, 'output')
                
                prompt = "<image>\n<|grounding|>Convert the document to markdown. "
                
                with torch.no_grad():
                    res = model.infer(
                        tokenizer=tokenizer,
                        prompt=prompt,
                        image_file=image_path,
                        output_path=output_path,
                        base_size=512,
                        image_size=512,
                        crop_mode=False,
                        save_results=False,
                        test_compress=True
                    )
                
                result_text = ""
                if isinstance(res, str) and res.strip():
                    result_text = res
                elif isinstance(res, dict):
                    result_text = res.get('text', res.get('result', str(res)))
                elif os.path.exists(output_path):
                    # Check if output_path is a directory or file
                    if os.path.isdir(output_path):
                        # Look for output files in the directory
                        possible_files = [
                            os.path.join(output_path, 'output.txt'),
                            os.path.join(output_path, 'result.txt'),
                            os.path.join(output_path, 'output.md'),
                        ]
                        found = False
                        for file_path in possible_files:
                            if os.path.exists(file_path) and os.path.isfile(file_path):
                                with open(file_path, 'r', encoding='utf-8') as f:
                                    result_text = f.read()
                                found = True
                                break
                        if not found:
                            # Try to find any .txt or .md file in the directory
                            try:
                                for file in os.listdir(output_path):
                                    file_path = os.path.join(output_path, file)
                                    if os.path.isfile(file_path) and file.endswith(('.txt', '.md')):
                                        with open(file_path, 'r', encoding='utf-8') as f:
                                            result_text = f.read()
                                        found = True
                                        break
                            except (OSError, PermissionError):
                                pass
                        if not found:
                            result_text = str(res) if res else ""
                    else:
                        # It's a file, read it
                        try:
                            with open(output_path, 'r', encoding='utf-8') as f:
                                result_text = f.read()
                        except (IOError, OSError):
                            result_text = str(res) if res else ""
                elif os.path.exists(output_path + '.txt') and os.path.isfile(output_path + '.txt'):
                    try:
                        with open(output_path + '.txt', 'r', encoding='utf-8') as f:
                            result_text = f.read()
                    except (IOError, OSError):
                        result_text = str(res) if res else ""
                else:
                    result_text = str(res) if res else ""
                
                if os.path.exists(image_path):
                    os.unlink(image_path)
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir, ignore_errors=True)
                
                return result_text
                
            except Exception as e:
                if os.path.exists(image_path):
                    os.unlink(image_path)
                raise e
        
        result = await loop.run_in_executor(None, run_inference)
        return result
    
    async def process_image(
        self,
        image: Image.Image,
        device: str = "cpu",
        model: str = "deepseek-ocr",
        output_format: str = "markdown"
    ) -> str:
        result = await self._process_image_ocr(image, device, model)
        
        if output_format == "text":
            result = result.replace("```", "").strip()
        
        return result
    
    async def process_pdf(
        self,
        pdf_content: bytes,
        device: str = "cpu",
        model: str = "deepseek-ocr",
        output_format: str = "markdown"
    ) -> str:
        device = self._get_device(device)
        
        loop = asyncio.get_event_loop()
        
        def pdf_to_images():
            images = pdf2image.convert_from_bytes(pdf_content, dpi=200)
            return images
        
        images = await loop.run_in_executor(None, pdf_to_images)
        
        results = []
        # Use tqdm for progress tracking
        for i, image in enumerate(tqdm(images, desc="Processing PDF pages", unit="page")):
            page_result = await self._process_image_ocr(image, device, model)
            results.append(page_result)
        
        combined_result = "\n\n---\n\n".join(results)
        
        if output_format == "text":
            combined_result = combined_result.replace("```", "").strip()
        
        return combined_result
    
    def get_memory_info(self) -> dict:
        """Trả về thông tin memory usage"""
        info = {
            "quantization": self.quantization,
            "torch_compile": self.use_torch_compile,
            "models_loaded": list(self.models.keys())
        }
        
        if torch.cuda.is_available():
            info["cuda_memory_allocated"] = torch.cuda.memory_allocated() / 1024**3  # GB
            info["cuda_memory_reserved"] = torch.cuda.memory_reserved() / 1024**3  # GB
        
        return info

