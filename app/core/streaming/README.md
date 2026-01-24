# 🌊 Streaming (SSE) Implementation

This folder contains the **Server-Sent Events (SSE) pattern** for LLM generation. The client receives tokens in **REAL-TIME** as they are generated, just like ChatGPT!

## 🎯 Pattern Overview

**Request → First Token (100ms) → More Tokens → ... → Done Signal**

This is the modern pattern used by ChatGPT, Claude, and Gemini:
1. Client sends HTTP POST request
2. Server returns streaming response IMMEDIATELY
3. Tokens arrive incrementally as generated
4. Client displays text word-by-word (typing effect)

Complex, but excellent user experience!

---

## 📂 What's Inside

```
streaming/
├── model.py    # ModelServerWrapper.generate_stream() - returns iterator immediately
├── queue.py    # stream_worker() - returns iterator, not text
└── README.md   # You are here!
```

**Architecture Note**: This module uses a **wrapper** around the shared `model_server` from `../model_base.py`. The actual model is loaded once and shared with the standard implementation.

---

## 🔄 How It Works

### Architecture Flow

```
[Client]
   │
   │ POST /api/v1/generate/stream
   │ {"gpt_uuid": "...", "prompt": "What is AI?"}
   ↓
[main.py: generate_stream()]
   │
   │ 1. Validate UUID
   │ 2. Create asyncio.Future
   │ 3. Put in stream_request_queue
   │ 4. await future  ⚡ (Gets iterator quickly!)
   ↓
[queue.py: stream_worker()]
   │
   │ 1. Pull from queue
   │ 2. Call model_server.generate_stream()  ⚡ (Returns IMMEDIATELY!)
   │ 3. Get iterator (not text!)
   │ 4. future.set_result(iterator)
   ↓
[model.py: generate_stream()]
   │
   │ 1. Build conversation context
   │ 2. Apply chat template
   │ 3. Tokenize
   │ 4. Create TextIteratorStreamer
   │ 5. Start background thread with model.generate()  🔄
   │ 6. Return iterator  ⚡ (Function exits immediately!)
   │
   │ [Background Thread]
   │ └→ model.generate() runs here
   │    └→ Tokens pushed to streamer as generated
   ↓
[main.py: event_generator()]
   │
   │ for token in streamer:  # Iterate as tokens arrive
   │     yield f"data: {json.dumps({'delta': token})}\n\n"
   ↓
[Client]
   │
   │ data: {"delta": "AI"}  ← t=100ms ✅ FIRST TOKEN!
   │ data: {"delta": " is"}  ← t=150ms
   │ data: {"delta": " artificial"}  ← t=200ms
   │ ...
   │ data: {"finish_reason": "stop"}  ← t=2500ms
   ✅ Complete response (text appeared word-by-word!)
```

### Timeline Visualization

```
Time:  0s      0.1s      0.2s      0.3s    ...    2.0s      2.5s
       │       │         │         │              │         │
Client ├───→ ✅────→ ✅────→ ✅──...──→ ✅────→ ✅
       │      "AI"    " is"  " art"       " int"  "."
       │                                                    │
       │ First token appears instantly!                    │
       │ User sees typing effect in real-time              │
       │                                                    │
Server │                                                    │
       ├→ Validate UUID (5ms)                              │
       ├→ Queue request (1ms)                              │
       ├→ Worker picks up (10ms)                           │
       ├→ Create streamer (5ms)                            │
       ├→ Start background thread (10ms)                   │
       ├→ Return iterator ───────→ ✅ (50ms total!)        │
       │                                                    │
       └→ [Background Thread]                              │
          ├→ Build context (20ms)                          │
          ├→ Tokenize (30ms)                               │
          └→ Generate tokens ──✅─→✅─→✅...─→✅─→✅─────→ │
             Token by token streaming to client            │

USER EXPERIENCE: Waits 100ms → Sees first word → Text types out
```

---

## 📄 model.py - The Streaming Generator Wrapper

### Shared Model Architecture

This module contains a **wrapper class** that delegates to the shared model server:

```python
# Import shared model server (singleton)
from app.core.model_base import model_server

class ModelServerWrapper:
    """Wrapper that uses shared model for streaming generation."""
    def __init__(self, shared_model):
        self.model_server = shared_model  # Reference to singleton
```

### Key Method: `generate_stream()`

```python
def generate_stream(self, prompt: str, config, history: list = None):
    """
    Generate response with TOKEN-BY-TOKEN streaming.
    
    KEY CHARACTERISTIC: This function returns IMMEDIATELY with an iterator.
    Tokens are generated in a background thread and yielded as ready.
    """
    # Use shared model's components
    tokenizer = self.model_server.tokenizer
    model = self.model_server.model
    device = self.model_server.device
    
    # Build conversation (same as standard)
    messages = [
        {"role": "system", "content": config.system_prompt}
    ]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": prompt})
    
    # Apply chat template
    text = tokenizer.apply_chat_template(messages, ...)
    
    # Tokenize
    model_inputs = tokenizer([text], return_tensors="pt").to(device)
    
    # 🔑 THE MAGIC: Create streaming iterator
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_special_tokens=True,  # Remove <|endoftext|>
        skip_prompt=True           # Only new tokens
    )
    
    # Prepare generation arguments (with streamer attached!)
    generation_kwargs = {
        **model_inputs,
        "max_new_tokens": config.max_new_tokens,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "do_sample": True,
        "streamer": streamer  # 🔑 This connects generation to streamer
    }
    
    # 🔑 THE TRICK: Run generation in background thread
    # model.generate() is blocking, so we run it in a thread
    # The thread will push tokens to the streamer as they're generated
    thread = threading.Thread(
        target=model.generate,
        kwargs=generation_kwargs
    )
    thread.start()  # ⚡ Returns IMMEDIATELY!
    
    # ⚡ CRITICAL: Function returns NOW (not in 2-3 seconds!)
    # The caller gets an iterator that will yield tokens as ready
    return streamer

# Export wrapper instance
streaming_model_wrapper = ModelServerWrapper(model_server)
```

### Why It Doesn't Block

**The Secret: TextIteratorStreamer + Background Thread**

1. **TextIteratorStreamer**: Thread-safe queue that yields tokens
   - Acts as a bridge between threads
   - Generation thread pushes tokens
   - Main thread iterates to pull tokens

2. **Background Thread**: Runs `model.generate()` asynchronously
   - Main thread returns immediately
   - Generation happens in parallel
   - No blocking the caller!

3. **Iterator Pattern**: Caller iterates to get tokens
   ```python
   streamer = model.generate_stream(...)  # Returns instantly!
   for token in streamer:  # Blocks until next token ready
       print(token, end='', flush=True)  # Real-time output!
   ```

### Threading Model

```
[Main Thread]                    [Background Thread]
     │                                   │
     ├─ create streamer                 │
     ├─ create thread ──────────────→   │
     ├─ start thread                    ├─ model.generate()
     ├─ return streamer  ⚡              │   (blocking, but in background!)
     │                                   │
[Caller iterates]                        │
     │                                   │
     ├─ for token in streamer:          │
     │   │                               ├─ generates "The"
     │   │ ← (waits for token) ←────────┤─ streamer.put("The")
     │   ├─ print("The")                │
     │   │                               ├─ generates " capital"
     │   │ ← (waits for token) ←────────┤─ streamer.put(" capital")
     │   ├─ print(" capital")           │
     │   ...                             ...
     │                                   ├─ generation complete
     │   ← (iteration ends) ←────────────┤─ streamer.end()
     └─ done!                            └─ thread exits
```

---

## 📨 queue.py - The Streaming Worker

### Key Function: `stream_worker()`

```python
from app.core.streaming.model import streaming_model_wrapper

async def stream_worker():
    """
    Process streaming requests ONE AT A TIME (FIFO queue).
    
    KEY DIFFERENCE: Returns an ITERATOR, not text.
    The endpoint iterates to get tokens and send via SSE.
    """
    while True:  # Run forever
        # Wait for next request (blocks if queue empty)
        prompt, config, history, future = await stream_request_queue.get()
        
        try:
            # THE NON-BLOCKING CALL
            # This returns IMMEDIATELY with an iterator!
            # No waiting for generation to complete.
            # Uses wrapper which delegates to shared model
            streamer = streaming_model_wrapper.generate_stream(prompt, config, history)
            
            # Send iterator back to waiting endpoint
            # Endpoint will iterate to get tokens as they arrive
            future.set_result(streamer)
            
        except Exception as e:
            future.set_exception(e)
        finally:
            stream_request_queue.task_done()
```

### The "Async Bridge" Pattern (Streaming Version)

```python
# In main.py (FastAPI endpoint):
future = asyncio.get_running_loop().create_future()  # Create promise
await stream_request_queue.put((prompt, config, history, future))  # Enqueue
streamer = await future  # Get iterator (fast!)

# Now iterate over streamer to get tokens
for token in streamer:  # Blocks until next token (but that's fast!)
    yield f"data: {json.dumps({'delta': token})}\n\n"  # Send SSE event

# In queue.py (worker):
streamer = model_server.generate_stream(...)  # Returns immediately
future.set_result(streamer)  # Fulfill promise → wakes up endpoint
```

**Why This Works**:
- Worker returns iterator immediately (not complete text)
- Endpoint gets iterator and starts sending tokens right away
- First token arrives in ~100ms (not 2-3 seconds!)
- User sees progress in real-time

---

## ✅ Advantages

### 1. Low Perceived Latency
**Benefit**: User sees first token in ~100ms!

**Why It Matters**:
- Feels 20x faster than standard approach
- Users know the system is working (not frozen)
- Psychological impact: "This is fast!"

**Example**:
```
Standard: Wait 2.5s → See "The capital of France is Paris."
Streaming: Wait 0.1s → See "The" → " capital" → " of" → ...

Same total time, but streaming FEELS much faster!
```

### 2. Progress Feedback
**Benefit**: User sees text appearing in real-time.

**Why It Matters**:
- No more "Is this broken?" confusion
- Can read while generation continues
- Can stop reading if answer is wrong

### 3. No Timeout Issues
**Benefit**: Connection stays alive with streaming events.

**Why It Matters**:
- Long responses (1000+ tokens) work fine
- No 30-second HTTP timeout risk
- Reliable for essay-length content

### 4. Cancellable
**Benefit**: User can stop generation mid-way.

**Why It Matters**:
- User realizes answer is wrong → Close connection → Saves GPU time
- User navigates away → Connection drops → Generation stops
- More efficient resource usage

### 5. Modern UX
**Benefit**: Matches ChatGPT, Claude, Gemini behavior.

**Why It Matters**:
- Users expect this pattern in AI apps
- Professional, polished user experience
- Competitive with industry standards

### 6. Use Cases
- ✅ **Interactive UIs**: Chat interfaces, Q&A apps
- ✅ **Long content**: Essays, articles, detailed explanations
- ✅ **Real-time demos**: Show AI "thinking" process
- ✅ **Mobile apps**: See progress over slow connections
- ✅ **Accessibility**: Screen readers can start reading sooner

---

## ⚠️ Disadvantages

### 1. Implementation Complexity
**Problem**: More moving parts than standard approach.

**Components Needed**:
- `TextIteratorStreamer` (thread-safe queue)
- Background thread (for generation)
- `asyncio` iteration (in endpoint)
- SSE event formatting
- Client-side SSE parsing

**Example**:
```python
# Standard (simple):
response = model.generate(prompt)
return {"answer": response}

# Streaming (complex):
streamer = TextIteratorStreamer(tokenizer, ...)
thread = threading.Thread(target=model.generate, kwargs={..., "streamer": streamer})
thread.start()
return streamer
# Then: iterate, format SSE, handle errors...
```

### 2. Client Complexity
**Problem**: Client must support SSE and parse events.

**Standard Client**:
```javascript
const response = await fetch('/generate', {method: 'POST', ...});
const data = await response.json();
console.log(data.answer);  // Simple!
```

**Streaming Client**:
```javascript
const response = await fetch('/generate/stream', {method: 'POST', ...});
const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    const text = decoder.decode(value);
    // Parse SSE format...
    // Handle multiple events...
    // Reconstruct full response...
}
// Much more complex!
```

### 3. Error Handling Complexity
**Problem**: Errors can occur mid-stream.

**Standard**: Simple HTTP error codes (404, 500)
```json
{"detail": "Error message"}  // Easy to handle
```

**Streaming**: Error events mixed with data
```
data: {"delta": "The"}
data: {"delta": " capital"}
data: {"error": "GPU out of memory"}  // Mid-stream error!
```

Client must:
- Check every event for errors
- Handle partial responses
- Decide what to show user

### 4. No Response Caching
**Problem**: Streaming responses can't be cached easily.

**Why**:
- Standard: Cache complete JSON response
- Streaming: Each event is unique, hard to cache SSE streams

**Impact**: Every request hits the GPU, even for identical queries.

### 5. Debugging Difficulty
**Problem**: Harder to debug streaming flows.

**Standard**: Single request/response, easy to log
**Streaming**: Multiple events, threading, iterators → complex traces

---

## 🎓 Teaching Points

### Concept 1: Iterator Pattern

**What is an Iterator?**
```python
# Standard function: returns value
def get_all_numbers():
    return [1, 2, 3, 4, 5]  # All at once

numbers = get_all_numbers()  # Waits for all
print(numbers)  # [1, 2, 3, 4, 5]

# Generator/Iterator: yields values incrementally
def get_numbers_streaming():
    yield 1  # Returns first, then pauses
    yield 2  # Returns second when asked
    yield 3  # ...
    yield 4
    yield 5

for num in get_numbers_streaming():  # Gets one at a time
    print(num)  # 1, then 2, then 3, ...
```

**TextIteratorStreamer** works the same way:
```python
streamer = model.generate_stream(...)  # Returns iterator
for token in streamer:  # Gets tokens as generated
    print(token)  # Real-time output!
```

### Concept 2: Threading Model

**Why We Need a Thread:**

```python
# Problem: This blocks the caller
response = model.generate(...)  # Waits 2-3 seconds
return response

# Solution: Run generation in background thread
thread = threading.Thread(target=model.generate, kwargs={...})
thread.start()  # Returns immediately!
return iterator  # Caller can start using it right away
```

**Thread Safety:**
- Main thread: Iterates streamer (pulling tokens)
- Background thread: Generates tokens (pushing to streamer)
- `TextIteratorStreamer`: Thread-safe queue between them

### Concept 3: Server-Sent Events (SSE)

**What is SSE?**
A protocol for server → client streaming over HTTP.

**Format:**
```
data: {JSON}\n\n
data: {JSON}\n\n
data: [DONE]\n\n
```

**Example:**
```
data: {"delta": "Hello"}\n\n
data: {"delta": " world"}\n\n
data: {"finish_reason": "stop"}\n\n
data: [DONE]\n\n
```

**Why SSE (not WebSocket)?**
- ✅ Simpler: Uses standard HTTP
- ✅ Automatic reconnection: Browser handles it
- ✅ One-way: Perfect for LLM streaming (server → client only)
- ❌ No binary data (text only)
- ❌ No client → server messages

For LLM streaming, SSE is perfect!

---

## 🧪 Experiments to Try

### Experiment 1: Measure First Token Latency
Add timing to `generate_stream()`:

```python
import time

def generate_stream(self, prompt, config, history=None):
    start = time.time()
    
    # ... create streamer ...
    thread.start()
    
    first_token_time = time.time() - start
    print(f"⚡ Function returned in: {first_token_time*1000:.1f}ms")
    
    return streamer
```

Compare with standard `generate()`. How much faster does the function return?

### Experiment 2: Watch Token Flow
Modify the endpoint to log tokens:

```python
for token in streamer:
    print(f"🔹 Token received: {repr(token)}")
    yield f"data: {json.dumps({'delta': token})}\n\n"
```

Observe real-time token generation!

### Experiment 3: Simulate Slow Generation
Add delay in background thread:

```python
# In model.py:
generation_kwargs = {
    ...,
    "max_new_tokens": 1,  # One token at a time
}

# In endpoint:
for token in streamer:
    time.sleep(0.5)  # Slow down for observation
    yield ...
```

See the streaming effect in slow motion!

### Experiment 4: Error Mid-Stream
Cause error after some tokens:

```python
# In model.py:
def generate_stream(self, prompt, config, history=None):
    # ... setup ...
    
    if "error" in prompt.lower():
        # Generate a few tokens, then fail
        def error_generator():
            for _ in range(3):
                yield "token"
            raise ValueError("Mid-stream error!")
        return error_generator()
    
    # ... normal code ...
```

How does client handle mid-stream errors?

---

## 💬 Discussion Questions

1. **Why does streaming FEEL faster if total time is the same?**
   - Hint: Think about human perception and feedback

2. **Could we cache streaming responses?**
   - Hint: Maybe by recording and replaying the stream?

3. **What happens if the background thread crashes?**
   - Hint: Iterator would block forever! Need timeout.

4. **Why use SSE instead of WebSocket?**
   - Hint: Think about connection complexity and use case

5. **How would you implement "stop generation" button?**
   - Hint: Close SSE connection, but thread keeps running...

---

## 📊 Performance Characteristics

| Metric | Value | Notes |
|--------|-------|-------|
| First token latency | ✅ 100ms | User sees response almost instantly |
| Total latency | 2-3s | Same as standard (same GPU work) |
| Memory overhead | ⚠️ Medium | Thread + iterator overhead |
| CPU overhead | ⚠️ Medium | SSE formatting + thread management |
| Network efficiency | ⚠️ Lower | Multiple SSE events vs one response |
| Timeout risk | ✅ None | Streaming keeps connection alive |
| User experience | ✅ Excellent | Real-time feedback, feels fast |
| Implementation complexity | ⚠️ High | Threading, iterators, SSE |

---

## 🎯 Key Takeaways

1. **Modern UX Pattern**: Industry standard for interactive AI apps
2. **Low Perceived Latency**: First token in 100ms (21x faster feeling!)
3. **Complex Implementation**: Threading, iterators, SSE formatting
4. **Great for UIs**: Interactive chat, Q&A, content generation
5. **Trade-off**: Complexity vs User Experience

---

## 🔗 Related Reading

- Compare with [`../standard/README.md`](../standard/README.md) - see the simpler alternative!
- Read [`../README.md`](../README.md) - side-by-side comparison
- Study [`model.py`](model.py) - see TextIteratorStreamer in action
- Study [`queue.py`](queue.py) - understand iterator passing

---

**Next Step**: Run `make compare` to see both patterns in action side-by-side! 🚀
