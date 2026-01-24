import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Import the SHARED model server from the base module
from app.core.model_base import model_server

class ModelServerWrapper:
    """
    Wrapper for the shared model server (STANDARD/NON-STREAMING VERSION).
    
    TEACHING NOTE: This is the TRADITIONAL approach - request/response pattern.
    The client sends a request and waits for the COMPLETE response before
    receiving ANY data. Simple and reliable, but high perceived latency.
    
    COMPARISON WITH STREAMING:
    - Standard: Client waits 3s → Gets full response at once
    - Streaming: Client waits 0.1s → Gets first token → Rest stream in
    
    This wrapper delegates to the shared model_server for actual model access.
    """
    def __init__(self, shared_model):
        """Initialize with reference to shared model server."""
        self.model_server = shared_model

    def generate(self, prompt: str, config, history: list = None):
        """
        Generate a response using the loaded model (STANDARD/BLOCKING VERSION).
        
        TEACHING NOTE: This is called by the queue worker (one at a time).
        The model sees the FULL conversation context every time.
        
        KEY CHARACTERISTIC: This function BLOCKS until generation is complete.
        The client gets NOTHING until all tokens are generated.
        
        FLOW:
        1. Build conversation (system + history + prompt)
        2. Apply chat template
        3. Tokenize input
        4. Generate ALL tokens (BLOCKS HERE - could be 1-5 seconds!)
        5. Decode to text
        6. Return complete response
        
        COMPARISON WITH STREAMING:
        - This returns: "The capital of France is Paris." (all at once)
        - Streaming yields: "The" → " capital" → " of" → " France" → ...
        """
        # Use the shared model server's components
        tokenizer = self.model_server.tokenizer
        model = self.model_server.model
        device = self.model_server.device
        
        # STEP 1: Build the conversation context
        messages = [
            {"role": "system", "content": config.system_prompt}
        ]
        
        # STEP 2: Add conversation history (if exists)
        if history:
            for turn in history:
                messages.append({"role": turn["role"], "content": turn["content"]})
        
        # STEP 3: Add the current user prompt
        messages.append({"role": "user", "content": prompt})

        # STEP 4: Apply Chat Template
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # STEP 5: Tokenize
        model_inputs = tokenizer([text], return_tensors="pt").to(device)

        # STEP 6: Generate the response (BLOCKING CALL)
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                do_sample=True
            )
        
        # STEP 7: Decode tokens back to text
        response = tokenizer.batch_decode(
            generated_ids[:, model_inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        )[0]
        
        return response

# Export wrapper instance that uses the shared model server
standard_model_wrapper = ModelServerWrapper(model_server)
