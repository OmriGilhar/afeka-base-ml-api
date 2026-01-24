"""
Shared Model Server (Singleton)

This module contains the SINGLE model server instance shared by both
standard and streaming implementations.

TEACHING NOTE: This is the "single source of truth" for the LLM.
Both patterns use the SAME model, just different generation methods.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ModelServer:
    """
    Singleton class that manages the LLM lifecycle.
    
    TEACHING NOTE: We use a class (not just functions) because:
    1. The model is HEAVY (~500MB in memory)
    2. Loading takes 5-10 seconds
    3. We want to load ONCE and reuse for all requests
    
    This instance is shared by BOTH standard and streaming implementations!
    """
    def __init__(self):
        # Small but capable instruction-tuned model (perfect for teaching!)
        self.model_name = "Qwen/Qwen2.5-0.5B-Instruct" 
        self.tokenizer = None
        self.model = None
        
        # DEVICE SELECTION: Priority order matters!
        # 1. CUDA (NVIDIA GPUs) - fastest for inference
        # 2. MPS (Apple Silicon M1/M2/M3) - 3-5x faster than CPU
        # 3. CPU - works everywhere but slow
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

    def load(self):
        """
        Load model and tokenizer into memory (called once at startup).
        
        TEACHING NOTE: This is SLOW! That's why we do it in lifespan startup.
        Downloads from HuggingFace on first run, then caches locally.
        """
        print(f"🚀 Loading {self.model_name} to {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # PRECISION: bfloat16 vs float32
        # - bfloat16: Half precision, 2x faster, uses 50% less VRAM (GPU only)
        # - float32: Full precision, required for CPU (no bfloat16 support)
        # Trade-off: Tiny accuracy loss for huge speed gain
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32
        ).to(self.device)
        print("✅ Model ready for inference (SHARED by standard & streaming).")

# SINGLETON PATTERN: Create ONE instance that's imported everywhere
# This ensures we never accidentally load the model twice (wastes memory!)
# Both standard and streaming modules import THIS SAME instance
model_server = ModelServer()
