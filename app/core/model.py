import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ModelServer:
    def __init__(self):
        # 2026's best-in-class tiny model
        self.model_name = "Qwen/Qwen2.5-0.5B-Instruct" 
        self.tokenizer = None
        self.model = None
        # Check for CUDA, Apple Silicon (MPS), or fallback to CPU
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

    def load(self):
        print(f"🚀 Loading {self.model_name} to {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # Use bfloat16 for speed and lower VRAM usage
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32
        ).to(self.device)
        print("✅ Model ready for inference.")

    def generate(self, prompt: str, config, history: list = None):
        # 1. Start with the System Prompt (The Persona)
        messages = [
            {"role": "system", "content": config.system_prompt}
        ]
        
        # 2. Add History (If provided)
        # This is where the 'Dudu' context gets added!
        if history:
            for turn in history:
                messages.append({"role": turn["role"], "content": turn["content"]})
        
        # 3. Add the current User Prompt
        messages.append({"role": "user", "content": prompt})

        # 4. Use the Chat Template
        # This formats the messages correctly for Qwen (e.g., <|im_start|>user...)
        text = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                do_sample=True
            )
        
        response = self.tokenizer.batch_decode(
            generated_ids[:, model_inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )[0]
        return response

# Singleton instance
model_server = ModelServer()