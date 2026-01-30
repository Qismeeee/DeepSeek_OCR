import torch
from transformers import AutoProcessor, AutoTokenizer, AutoConfig
from PIL import Image
import pdf2image
import io
import asyncio
import tempfile
import os
import shutil
from typing import Optional

os.environ["UNSLOTH_WARN_UNINITIALIZED"] = '0'

class OCRService:
    def __init__(self):
        self.models = {}
        self.processors = {}
        self.tokenizers = {}
    
    def _get_device(self, device: str) -> str:
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            return "cpu"
        return device
    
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
        
        print(f"Loading model {model_id} on {device}...")
        
        loop = asyncio.get_event_loop()
        
        def load():
            processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            
            model_class = None
            if hasattr(config, 'auto_map') and config.auto_map:
                if 'AutoModel' in config.auto_map:
                    model_class_path = config.auto_map['AutoModel']
                    if isinstance(model_class_path, str) and '.' in model_class_path:
                        parts = model_class_path.split('.')
                        module_name = '.'.join(parts[:-1])
                        class_name = parts[-1]
                        try:
                            import importlib
                            module = importlib.import_module(module_name)
                            model_class = getattr(module, class_name)
                        except:
                            pass
            
            if model_class:
                model = model_class.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    dtype="auto"
                )
            else:
                from transformers import AutoModel
                model = AutoModel.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    dtype="auto"
                )
            
            model = model.to(device)
            model.eval()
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
                        base_size=1024,
                        image_size=640,
                        crop_mode=True,
                        save_results=True,
                        test_compress=True
                    )
                
                result_text = ""
                if isinstance(res, str):
                    result_text = res
                elif os.path.exists(output_path):
                    with open(output_path, 'r', encoding='utf-8') as f:
                        result_text = f.read()
                elif os.path.exists(output_path + '.txt'):
                    with open(output_path + '.txt', 'r', encoding='utf-8') as f:
                        result_text = f.read()
                else:
                    if isinstance(res, dict):
                        result_text = res.get('text', res.get('result', str(res)))
                    else:
                        result_text = str(res)
                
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
        for i, image in enumerate(images):
            print(f"Processing page {i+1}/{len(images)}...")
            page_result = await self._process_image_ocr(image, device, model)
            results.append(page_result)
        
        combined_result = "\n\n---\n\n".join(results)
        
        if output_format == "text":
            combined_result = combined_result.replace("```", "").strip()
        
        return combined_result

