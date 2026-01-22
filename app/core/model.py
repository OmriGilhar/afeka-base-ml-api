import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ModelServer:
    """
    Singleton class that manages the LLM lifecycle.
    
    TEACHING NOTE: We use a class (not just functions) because:
    1. The model is HEAVY (~500MB in memory)
    2. Loading takes 5-10 seconds
    3. We want to load ONCE and reuse for all requests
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
        print("✅ Model ready for inference.")

    def generate(self, prompt: str, config, history: list = None):
        """
        Generate a response using the loaded model.
        
        TEACHING NOTE: This is called by the queue worker (one at a time).
        The model sees the FULL conversation context every time.
        """
        # STEP 1: Build the conversation context
        # The system prompt sets the "personality" (e.g., "You are a pirate named Dudu")
        messages = [
            {"role": "system", "content": config.system_prompt}
        ]
        
        # STEP 2: Add conversation history (if exists)
        # This enables multi-turn conversations with memory
        # Example: [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
        if history:
            for turn in history:
                messages.append({"role": turn["role"], "content": turn["content"]})
        
        # STEP 3: Add the current user prompt
        messages.append({"role": "user", "content": prompt})

        # STEP 4: Apply Chat Template
        # Different models use different formats (Qwen uses <|im_start|> tags)
        # The template converts our dict format into the model's expected string format
        # add_generation_prompt=True adds the assistant's turn indicator
        text = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # STEP 5: Tokenize (convert text → numbers the model understands)
        # return_tensors="pt" = PyTorch tensors
        # .to(device) moves tensors to GPU/CPU
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        # STEP 6: Generate the response
        # torch.no_grad() = Don't calculate gradients (we're not training, just inferencing)
        # This saves memory and speeds up generation by ~30%
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=config.max_new_tokens,  # Length limit
                temperature=config.temperature,        # Randomness (0=deterministic, 1=creative)
                top_p=config.top_p,                   # Nucleus sampling (diversity control)
                do_sample=True                        # Enable sampling (vs greedy/beam search)
            )
        
        # STEP 7: Decode tokens back to text
        # We slice [:, input_length:] to remove the input prompt from output
        # (We only want the NEW tokens the model generated)
        # skip_special_tokens removes <|endoftext|> and similar markers
        response = self.tokenizer.batch_decode(
            generated_ids[:, model_inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )[0]
        return response

# SINGLETON PATTERN: Create ONE instance that's imported everywhere
# This ensures we never accidentally load the model twice (wastes memory!)
# All modules import THIS instance, not the class
model_server = ModelServer()