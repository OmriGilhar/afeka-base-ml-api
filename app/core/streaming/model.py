import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import threading

# Import the SHARED model server from the base module
from app.core.model_base import model_server

class ModelServerWrapper:
    """
    Wrapper for the shared model server (STREAMING VERSION).
    
    TEACHING NOTE: This is the MODERN approach - Server-Sent Events (SSE) pattern.
    The client receives tokens in REAL-TIME as they are generated, just like ChatGPT!
    Better user experience, lower perceived latency.
    
    COMPARISON WITH STANDARD:
    - Standard: Client waits 3s → Gets full response at once
    - Streaming: Client waits 0.1s → Gets first token → Rest stream in
    
    This wrapper delegates to the shared model_server for actual model access.
    """
    def __init__(self, shared_model):
        """Initialize with reference to shared model server."""
        self.model_server = shared_model

    def generate_stream(self, prompt: str, config, history: list = None):
        """
        Generate a response with TOKEN-BY-TOKEN STREAMING (STREAMING VERSION).
        
        TEACHING NOTE: This returns a TextIteratorStreamer that yields tokens
        as they're generated. The model.generate() runs in a separate thread,
        and tokens are passed to the main thread via the streamer.
        
        This is how ChatGPT, Claude, Gemini, etc. implement real-time streaming!
        """
        # Use the shared model server's components
        tokenizer = self.model_server.tokenizer
        model = self.model_server.model
        device = self.model_server.device
        
        # STEP 1-3: Build conversation context
        messages = [
            {"role": "system", "content": config.system_prompt}
        ]
        
        if history:
            for turn in history:
                messages.append({"role": turn["role"], "content": turn["content"]})
        
        messages.append({"role": "user", "content": prompt})

        # STEP 4: Apply chat template
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # STEP 5: Tokenize
        model_inputs = tokenizer([text], return_tensors="pt").to(device)

        # STEP 6: Create the streaming iterator
        streamer = TextIteratorStreamer(
            tokenizer, 
            skip_special_tokens=True,
            skip_prompt=True
        )
        
        # STEP 7: Prepare generation arguments
        generation_kwargs = {
            **model_inputs,
            "max_new_tokens": config.max_new_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "do_sample": True,
            "streamer": streamer
        }
        
        # STEP 8: Run generation in separate thread
        thread = threading.Thread(
            target=model.generate, 
            kwargs=generation_kwargs
        )
        thread.start()
        
        # STEP 9: Return the streamer iterator IMMEDIATELY
        return streamer

# Export wrapper instance that uses the shared model server
streaming_model_wrapper = ModelServerWrapper(model_server)
