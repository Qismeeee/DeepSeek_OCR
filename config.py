"""
Configuration file for DeepSeek-OCR-2 API
"""

# Maximum concurrency for vLLM model inference
# This controls how many sequences can be processed in parallel
# Lower values use less GPU memory, higher values improve throughput
MAX_CONCURRENCY = 8

# Number of worker threads for image preprocessing
# Used in ThreadPoolExecutor for parallel image processing
NUM_WORKERS = 4

# Base prompt template for OCR tasks
# Note: Task-specific prompts are defined inline in run_ocr() function
# This can be used as a fallback or base template
PROMPT = '<image>\n<|grounding|>Convert the document to markdown.'

