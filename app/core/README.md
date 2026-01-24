# 🧠 Core Module: The Engine Room

Welcome to the `core/` folder - the heart of the LLM API! This is where the "business logic" lives, separate from HTTP handling (which lives in `main.py`).

## 🆕 **UPDATED ARCHITECTURE: Dual-Pattern Design**

This folder now demonstrates **TWO different architectural patterns** for LLM generation:

1. **Standard (Non-Streaming)**: Traditional request-response pattern
2. **Streaming (SSE)**: Real-time token-by-token delivery

Both patterns share the same model server but use different queue workers and generation methods. This makes it easy to compare and understand the trade-offs!

---

## 📂 What's Inside

```
core/
├── README.md           # You are here! Comparison guide
├── model_base.py       # SHARED ModelServer (singleton)
├── sessions.py         # SessionStore: Shared by both patterns
├── standard/           # NON-STREAMING implementation
│   ├── model.py        # Wrapper with generate() - blocks until complete
│   ├── queue.py        # worker() - returns complete text
│   └── README.md       # Deep dive into standard pattern
└── streaming/          # STREAMING implementation
    ├── model.py        # Wrapper with generate_stream() - returns iterator
    ├── queue.py        # stream_worker() - returns iterator
    └── README.md       # Deep dive into streaming pattern
```

**Key Architecture**: `model_base.py` contains the **single** model instance that both patterns share. Each pattern has a **wrapper** that uses this shared model in different ways.

---

## 🔄 Side-by-Side Comparison

### Architecture Diagrams

#### Standard (Non-Streaming) Flow
```
Client Request
     ↓
[FastAPI Endpoint]
     ↓
[Standard Queue] ────→ [Standard Worker]
     ↓                       ↓
[await future]      [model.generate()]
     ↓                    (BLOCKS 2-3s)
     ↓                       ↓
     ↓              [future.set_result("Complete text")]
     ↓                       ↓
[Client receives] ←────────┘
{"answer": "The capital of France is Paris."}

TIMELINE:
t=0.0s: Request sent
t=2.5s: Client receives full response ✅
```

#### Streaming (SSE) Flow
```
Client Request
     ↓
[FastAPI Endpoint]
     ↓
[Streaming Queue] ───→ [Streaming Worker]
     ↓                       ↓
[await future]      [model.generate_stream()]
     ↓                  (Returns IMMEDIATELY)
     ↓                       ↓
[Get iterator]  ←──────[future.set_result(streamer)]
     ↓
[Iterate tokens]
data: {"delta": "The"}         ← t=0.1s ✅
data: {"delta": " capital"}    ← t=0.2s
data: {"delta": " of"}         ← t=0.3s
data: {"delta": " France"}     ← t=0.4s
...
data: {"finish_reason": "stop"} ← t=2.5s

TIMELINE:
t=0.0s:  Request sent
t=0.1s:  First token arrives ✅ (25x faster perceived latency!)
t=2.5s:  Final token arrives
```

---

## 📊 Detailed Comparison Table

| Aspect | Standard (Non-Streaming) | Streaming (SSE) |
|--------|-------------------------|-----------------|
| **Response Pattern** | Single complete response | Multiple incremental events |
| **User Experience** | Loading spinner → Full text appears | Text appears word-by-word like typing |
| **First Token Latency** | ⚠️ High (2-3s for complete generation) | ✅ Low (~100ms) |
| **Total Generation Time** | 2-3 seconds | 2-3 seconds (same!) |
| **Perceived Speed** | ⚠️ Feels slow (wait for everything) | ✅ Feels fast (see progress immediately) |
| **Network Overhead** | ✅ Single HTTP request/response | ⚠️ Multiple SSE events |
| **Implementation Complexity** | ✅ Simple (standard HTTP) | ⚠️ Complex (SSE, iterators, threading) |
| **Error Handling** | ✅ Standard HTTP errors (500, 404) | ⚠️ SSE error events (client must parse) |
| **Client Compatibility** | ✅ Any HTTP client | ⚠️ Must support SSE (most modern browsers do) |
| **Cancellation** | ⚠️ Hard (request already processing) | ✅ Easy (close SSE connection) |
| **Long Responses** | ⚠️ Risk of timeouts (>30s) | ✅ No timeouts (streaming keeps connection alive) |
| **Best For** | APIs, batch processing, short responses | Interactive UIs, chatbots, long content |
| **Industry Examples** | Traditional REST APIs | ChatGPT, Claude, Gemini |

---

## 💡 Key Insights

### Insight 1: Same Model, Different Delivery

Both patterns use the **EXACT SAME** model server instance (from `model_base.py`)! The difference is **how** we use it:

**Shared Foundation:**
```python
# In model_base.py - loaded ONCE at startup
model_server = ModelServer()  # Singleton instance
model_server.load()  # Loads model into GPU memory
```

**Standard Pattern:**
```python
# In standard/model.py - wrapper delegates to shared model
wrapper = ModelServerWrapper(model_server)
response = wrapper.generate(prompt)  # Blocks until complete
return {"answer": response}          # Send all at once
```

**Streaming Pattern:**
```python
# In streaming/model.py - wrapper delegates to shared model
wrapper = ModelServerWrapper(model_server)
streamer = wrapper.generate_stream(prompt)  # Returns iterator immediately
for token in streamer:                      # Iterate as tokens arrive
    yield f"data: {json.dumps({'delta': token})}\n\n"
```

### Insight 2: Perception vs Reality

**MYTH**: Streaming is faster for generation.  
**REALITY**: Both take the same time (~2.5s for 50 tokens).

**THE DIFFERENCE**: When the user sees the FIRST token!
- Standard: Wait 2.5s → See everything
- Streaming: Wait 0.1s → See first token (21x faster perception!)

### Insight 3: Complexity Trade-off

**Standard** is simpler:
- Synchronous `generate()` call
- Return string
- Standard HTTP response

**Streaming** is more complex:
- `TextIteratorStreamer` (thread-safe queue)
- Background thread for generation
- `asyncio` iteration
- SSE event formatting
- Client-side SSE parsing

**WHEN TO USE WHICH?**
- Standard: Internal APIs, batch jobs, simple clients
- Streaming: User-facing UIs, long content, modern web apps

### Insight 4: Both Serialize GPU Access

**IMPORTANT**: Both patterns use queues to prevent GPU conflicts!

```
[Multiple Clients] → [Standard Queue]   → [Standard Worker] ┐
                                                             ├→ [GPU]
[Multiple Clients] → [Streaming Queue]  → [Streaming Worker]┘
```

Only ONE worker (standard OR streaming) uses the GPU at a time.  
This ensures no race conditions or memory conflicts.

---

## 🧪 Comparing the Code

### Shared Model Server: `core/model_base.py`
```python
class ModelServer:
    """Singleton model server shared by both patterns."""
    def __init__(self):
        self.model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load(self):
        """Load model once at startup."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(...)
        print("✅ Model ready (SHARED by standard & streaming)")

# Create singleton instance
model_server = ModelServer()
```

### Model Generation

#### Standard: `core/standard/model.py`
```python
class ModelServerWrapper:
    """Wrapper that uses shared model for standard generation."""
    def __init__(self, shared_model):
        self.model_server = shared_model  # Reference to singleton
    
    def generate(self, prompt: str, config, history: list = None):
        """BLOCKS until generation complete, returns full text."""
        # Use shared model's components
        tokenizer = self.model_server.tokenizer
        model = self.model_server.model
        
        # ... build messages, tokenize ...
        
        with torch.no_grad():
            generated_ids = model.generate(  # ⚠️ BLOCKS HERE (2-3s)
                **model_inputs,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                do_sample=True
            )
        
        response = tokenizer.batch_decode(...)
        return response  # Return complete string

# Export wrapper instance using shared model
standard_model_wrapper = ModelServerWrapper(model_server)
```

#### Streaming: `core/streaming/model.py`
```python
class ModelServerWrapper:
    """Wrapper that uses shared model for streaming generation."""
    def __init__(self, shared_model):
        self.model_server = shared_model  # Reference to singleton
    
    def generate_stream(self, prompt: str, config, history: list = None):
        """Returns iterator IMMEDIATELY, tokens arrive incrementally."""
        # Use shared model's components
        tokenizer = self.model_server.tokenizer
        model = self.model_server.model
        
        # ... build messages, tokenize ...
        
        # Create streaming iterator
        streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)
        
        generation_kwargs = {
            **model_inputs,
            "max_new_tokens": config.max_new_tokens,
            "streamer": streamer  # 🔑 Connect generation to streamer
        }
        
        # Run generation in background thread
        thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()  # ✅ Returns IMMEDIATELY!
        
        return streamer  # Return iterator, not text

# Export wrapper instance using shared model
streaming_model_wrapper = ModelServerWrapper(model_server)
```

### Queue Workers

#### Standard: `core/standard/queue.py`
```python
from app.core.standard.model import standard_model_wrapper

async def worker():
    while True:
        prompt, config, history, future = await request_queue.get()
        
        try:
            response = standard_model_wrapper.generate(prompt, config, history)  # Blocks
            future.set_result(response)  # Send complete text
        except Exception as e:
            future.set_exception(e)
```

#### Streaming: `core/streaming/queue.py`
```python
from app.core.streaming.model import streaming_model_wrapper

async def stream_worker():
    while True:
        prompt, config, history, future = await stream_request_queue.get()
        
        try:
            streamer = streaming_model_wrapper.generate_stream(prompt, config, history)  # Immediate
            future.set_result(streamer)  # Send iterator, not text!
        except Exception as e:
            future.set_exception(e)
```

---

## 🎓 Learning Path

We recommend studying in this order:

### Step 1: Understand the Shared Foundation
1. Read [`sessions.py`](sessions.py) - see how UUIDs map to configs
2. Understand the singleton pattern (one model, many requests)

### Step 2: Master Standard Pattern First
1. Read [`standard/README.md`](standard/README.md) - full explanation
2. Study [`standard/model.py`](standard/model.py) - see `generate()`
3. Study [`standard/queue.py`](standard/queue.py) - see `worker()`
4. Trace a request through the full flow

### Step 3: Compare with Streaming Pattern
1. Read [`streaming/README.md`](streaming/README.md) - full explanation
2. Study [`streaming/model.py`](streaming/model.py) - see `generate_stream()`
3. Study [`streaming/queue.py`](streaming/queue.py) - see `stream_worker()`
4. Compare line-by-line with standard version

### Step 4: Test Both Patterns
1. Run `make compare` - interactive comparison test
2. Observe first token latency differences
3. Test with different response lengths
4. Experiment with concurrent requests

---

## 🔬 Lab Experiments

### Experiment 1: Latency Measurement
Add timing to both workers:
```python
# In worker():
import time
start = time.time()
response = model_server.generate(...)
print(f"Standard generation took: {time.time() - start:.2f}s")
```

Run identical prompts through both endpoints. What do you observe?

### Experiment 2: Queue Visualization
Add logging to see queue depths:
```python
# In both workers:
print(f"Standard queue: {request_queue.qsize()}")
print(f"Streaming queue: {stream_request_queue.qsize()}")
```

Send 10 requests to each endpoint simultaneously. How do they behave?

### Experiment 3: Error Handling
Cause an intentional error during generation:
```python
# In generate():
if "error" in prompt.lower():
    raise ValueError("Intentional error for testing")
```

How does each pattern surface the error to the client?

### Experiment 4: Long Response Test
Set `max_new_tokens=500` and ask for an essay.

**Hypothesis**: Streaming should feel much faster for long responses.  
**Test it**: Run the comparison test and observe user experience!

---

## 💬 Discussion Questions

1. **Why doesn't streaming improve total generation time?**
   - Hint: Think about GPU processing speed vs network transmission speed

2. **When would you choose standard over streaming?**
   - Hint: Consider client complexity, API vs UI, response length

3. **Could we combine both patterns?**
   - Hint: What if we returned partial results every 10 tokens?

4. **How would you add cancellation to standard generation?**
   - Hint: It's very hard! Why is streaming easier?

5. **What happens if 100 requests hit each endpoint simultaneously?**
   - Hint: Think about queue serialization and wait times

---

## 📚 Further Reading

- **SSE Specification**: [MDN Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events)
- **TextIteratorStreamer**: [HuggingFace Docs](https://huggingface.co/docs/transformers/main_classes/streamer)
- **Threading vs Asyncio**: [Python Concurrency Guide](https://docs.python.org/3/library/concurrency.html)
- **OpenAI Streaming API**: [OpenAI Docs](https://platform.openai.com/docs/api-reference/streaming)

---

## 🎯 Key Takeaways

1. **Same Model, Different Delivery**: Both use identical LLM, different response patterns
2. **Perception Matters**: Streaming feels 20x faster due to first token latency
3. **Complexity Trade-off**: Standard is simpler, Streaming is better UX
4. **Use Case Driven**: Choose based on client needs (API vs UI)
5. **Both Need Queues**: GPU serialization is required regardless of pattern

---

**Remember**: The best architecture depends on your use case! This codebase lets you experiment with both and choose wisely. 🚀

Happy learning! Study the code, run the tests, and build your understanding step by step.
