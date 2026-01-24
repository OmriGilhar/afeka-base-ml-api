# 🎓 Afeka Base LLM API Lab

Welcome to the **Simple LLM API Lab**! This project is designed for teaching the fundamentals of building production-ready Machine Learning APIs. The codebase is heavily commented to help you understand each design decision.

## Introduction to LLM API basics
- **API for LLMs**: Using API methods to serve predictions of next token/s
- **Making API maintainable and efficient** - Resource limitations
- **API in scale** - Sync vs Asyc
- **API Framework** - Multiple Python frameworks for LLM API

## 📚 What You'll Learn

- **FastAPI**: Modern, fast web framework for building APIs
- **LLM Integration**: Using Hugging Face Transformers with a real language model
- **Async Patterns**: Managing concurrent requests with asyncio
- **Session Management**: Handling multiple users with different configurations
- **Queue-Based Architecture**: Serializing GPU access to prevent race conditions
- **Load Testing**: Understanding system performance under stress

---

## 🏗️ Architecture Overview

This is a **session-based LLM API** that allows multiple clients to:
1. **Allocate** a "GPT" with custom configurations (persona, temperature, etc.)
2. **Generate** text responses with optional conversation history
3. **Deallocate** when done

### Why This Architecture?

**The GPU Problem**: GPUs can only run one inference at a time efficiently. If multiple requests hit the model simultaneously, they compete for resources, causing crashes or slowdowns.

**The Solution**: A **single-worker queue pattern**:
- All generation requests go into an `asyncio.Queue`
- One background worker processes them sequentially
- Clients get responses via `asyncio.Future` objects

---

## 🔄 Request Flow Diagram

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │
       │ POST /allocate (config)
       ▼
┌─────────────────────────────────────────────┐
│          FastAPI Server (main.py)           │
│  ┌────────────────────────────────────┐     │
│  │  SessionStore (sessions.py)        │     │
│  │  • Creates UUID                    │     │
│  │  • Stores GPTConfig in dict        │     │
│  └────────────────────────────────────┘     │
└──────┬──────────────────────────────────────┘
       │
       │ Returns: gpt_uuid
       ▼
┌─────────────┐
│   Client    │ (stores UUID)
└──────┬──────┘
       │
       │ POST /generate (uuid, prompt, history)
       ▼
┌─────────────────────────────────────────────┐
│          FastAPI Server (main.py)           │
│  1. Validates UUID exists                   │
│  2. Creates asyncio.Future                  │
│  3. Puts (prompt, config, history, future)  │
│     into request_queue                      │
│  4. Awaits future (blocks until worker done)│
└──────┬──────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────┐
│       Background Worker (queue.py)          │
│  • Runs in infinite loop                    │
│  • Pulls from queue                         │
│  • Calls model_server.generate()            │
│  • Sets result on future                    │
└──────┬──────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────┐
│       Model Server (model.py)               │
│  1. Builds chat messages:                   │
│     • System prompt (persona)               │
│     • Conversation history                  │
│     • Current user prompt                   │
│  2. Applies chat template (Qwen format)     │
│  3. Runs model.generate() on GPU            │
│  4. Returns response text                   │
└──────┬──────────────────────────────────────┘
       │
       │ Response bubbles back up
       ▼
┌─────────────┐
│   Client    │ (receives answer)
└─────────────┘
```

---

## 📦 Project Structure

```
afeka-base-ml-api/
├── app/
│   ├── main.py              # FastAPI app & endpoints
│   ├── core/
│   │   ├── model.py         # ModelServer (loads & runs LLM)
│   │   ├── queue.py         # Request queue & worker
│   │   └── sessions.py      # Session management (UUID → config)
│   └── schemas/
│       └── schemas.py       # Pydantic models (request/response)
├── tests/
│   ├── stress_test.py       # Interactive load testing
│   └── load_test_visualized.py  # Generate performance graphs
├── requirements.txt         # Python dependencies
├── Makefile                 # Convenience commands
└── README.md                # You are here!
```

---

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
make venv
source .venv/bin/activate

# Install dependencies
make install
```

### 2. Run the Server

```bash
make run
```

The server starts on `http://localhost:8000`

🎉 **First Startup**: The model (~500MB) downloads automatically from Hugging Face.

---

## 🔌 API Endpoints

### 1. **Allocate a GPT Session**

**POST** `/api/v1/allocate`

Create a new LLM session with custom configuration.

**Request Body:**
```json
{
  "system_prompt": "You are Dudu, a friendly pirate assistant.",
  "temperature": 0.9,
  "top_p": 0.95,
  "max_new_tokens": 200
}
```

**Response:**
```json
{
  "gpt_uuid": "a3f2e1d4-..."
}
```

💡 **Save this UUID!** You'll need it for generation requests.

---

### 2. **Generate Text**

**POST** `/api/v1/generate`

Generate a response from your allocated GPT.

**Request Body:**
```json
{
  "gpt_uuid": "a3f2e1d4-...",
  "prompt": "What's the best treasure you've found?",
  "history": [
    {"role": "user", "content": "Ahoy! What's your name?"},
    {"role": "assistant", "content": "Arrr! I be Dudu the pirate!"}
  ]
}
```

**Response:**
```json
{
  "answer": "Ahoy matey! The finest treasure I've found..."
}
```

🔑 **History is Optional**: Leave it empty `[]` for stateless requests.

---

### 3. **Deallocate Session**

**DELETE** `/api/v1/deallocate?gpt_uuid=a3f2e1d4-...`

Clean up when done (frees memory).

**Response:**
```json
{
  "status": "success"
}
```

---

## 🌊 **NEW: Streaming vs Non-Streaming**

This API now supports **TWO generation patterns** for educational comparison!

### Pattern Comparison

| Aspect | Standard `/generate` | Streaming `/generate/stream` |
|--------|---------------------|------------------------------|
| **Response** | Complete text at once | Tokens in real-time |
| **First Token** | ⚠️ 2-3s (wait for all) | ✅ ~100ms |
| **User Experience** | Loading spinner → Full text | Text types out word-by-word |
| **Complexity** | ✅ Simple | ⚠️ Complex (SSE) |
| **Best For** | APIs, batch processing | Interactive UIs, chatbots |

### Try the Streaming Endpoint

**POST** `/api/v1/generate/stream`

Same request format as `/generate`, but returns Server-Sent Events (SSE):

**Response Stream:**
```
data: {"delta": "The"}
data: {"delta": " capital"}
data: {"delta": " of"}
data: {"delta": " France"}
data: {"delta": " is"}
data: {"delta": " Paris"}
data: {"delta": "."}
data: {"finish_reason": "stop"}
data: [DONE]
```

💡 **Experience the Difference**: Streaming feels 20x faster due to immediate feedback!

### Interactive Comparison Test

Run the side-by-side comparison:

```bash
make compare
```

This launches an interactive test that demonstrates:
- ✅ Real-time token streaming (like ChatGPT!)
- ⏱️ Latency measurements (first token vs total time)
- 📊 Performance comparison
- 🎯 Multiple test scenarios

**What You'll See:**
```
Standard:    [████████████] Complete! (2.5s)
             "The capital of France is Paris."

Streaming:   The| capital| of| France| is| Paris|.
             First token: 0.1s | Total: 2.5s
             
Result: Streaming feels 25x faster!
```

### Architecture

Both patterns share the same model but use different delivery mechanisms:

```
                    ┌─────────────────┐
                    │   Model Server   │ (Singleton)
                    └────────┬─────────┘
                             │
                ┌────────────┴────────────┐
                │                         │
        ┌───────▼───────┐         ┌──────▼────────┐
        │ Standard Queue│         │Streaming Queue│
        │   (generate)  │         │ (gen_stream)  │
        └───────┬───────┘         └──────┬────────┘
                │                         │
                ▼                         ▼
        Returns complete text      Returns iterator
        {"answer": "..."}         SSE: data: {...}\n\n
```

### Code Exploration

The codebase is organized for easy comparison:

```
app/core/
├── standard/          # Traditional pattern
│   ├── model.py       # generate() - blocks until complete
│   ├── queue.py       # worker() - returns full text
│   └── README.md      # Deep dive into standard pattern
└── streaming/         # Modern SSE pattern
    ├── model.py       # generate_stream() - returns iterator
    ├── queue.py       # stream_worker() - passes iterator
    └── README.md      # Deep dive into streaming pattern
```

📚 **Learn More**: Read [`app/core/README.md`](app/core/README.md) for detailed comparison!

---

## 🧪 Testing & Load Analysis

### Run Stress Test

```bash
make stress
```

Opens an interactive menu to:
- Send 1-500 concurrent requests
- See average response times
- Generate interactive HTML reports with graphs

### Run Automated Load Test

```bash
make load-test
```

Generates an interactive HTML report with:
- Response time distribution
- Throughput over time
- Percentile analysis (p50, p95, p99)

---

## 🔬 Key Concepts to Understand

### 1. **Why Async Queue?**

```python
# ❌ WRONG: Multiple requests hit GPU simultaneously
response = model.generate(prompt)  # Race condition!

# ✅ CORRECT: Serialize through queue
await request_queue.put((prompt, config, future))
# Worker processes one at a time
```

### 2. **Session Store Pattern**

Instead of loading a new model per request, we:
- Store configurations by UUID
- Reuse the same model server
- Customize behavior via `system_prompt` and sampling parameters

### 3. **Chat History**

The `history` parameter enables **multi-turn conversations**:
```python
messages = [
    {"role": "system", "content": "You are Dudu..."},
    {"role": "user", "content": "What's your name?"},
    {"role": "assistant", "content": "I'm Dudu!"},
    {"role": "user", "content": "Tell me a joke"}  # Current prompt
]
```

The model sees the full context!

---

## 🛠️ Development Tips

### View Auto-Generated API Docs

FastAPI generates interactive documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Check Device Usage

The model automatically detects:
- **CUDA** (NVIDIA GPUs)
- **MPS** (Apple Silicon M1/M2/M3)
- **CPU** (fallback)

Look for startup logs:
```
🚀 Loading Qwen/Qwen2.5-0.5B-Instruct to mps...
✅ Model ready for inference.
```

### Clean Up Artifacts

```bash
make clean
```

Removes `__pycache__`, `.pyc`, and other Python build artifacts.

---

## 📊 Performance Expectations

**Hardware**: M1/M2 Mac or NVIDIA GPU

| Metric | Value |
|--------|-------|
| Model Size | ~500MB |
| Cold Start | 5-10 seconds |
| Inference (50 tokens) | 1-3 seconds |
| Concurrent Users | Limited by queue (sequential) |

💡 **For Production**: You'd add:
- Model batching (process multiple requests together)
- Horizontal scaling (multiple worker pods)
- Redis for distributed sessions
- GPU pools with load balancing

---

## 🎯 Lab Exercises

### Exercise 1: Basic Usage
1. Start the server
2. Use `curl` or Postman to allocate a GPT
3. Generate 3 responses with conversation history
4. Deallocate the session

### Exercise 2: Persona Experiment
Create two different personas:
- One serious assistant
- One playful pirate

Compare how `temperature` affects responses (try 0.1 vs 0.95).

### Exercise 3: Stress Testing
1. Run stress test with 10 concurrent requests
2. Note the average response time
3. Run again with 100 requests
4. Explain why response time increases linearly

### Exercise 4: Code Deep Dive
Read through the codebase (it's well-commented!) and answer:
- What happens if you send an invalid UUID?
- How does the worker know which request to respond to?
- Why use `bfloat16` instead of `float32`?

---

## 🐛 Troubleshooting

### Model Won't Load
```
Error: "CUDA out of memory"
```
**Solution**: The model loads entirely in VRAM. Try:
- Closing other GPU applications
- Using CPU mode (slower but works)

### Port Already in Use
```
Error: "Address already in use"
```
**Solution**: Kill existing server:
```bash
lsof -ti:8000 | xargs kill -9
make run
```

### Slow on CPU
The model will work on CPU but expect 10x slower inference. This is normal!

---

## 📖 Further Reading

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Transformers Library Guide](https://huggingface.co/docs/transformers)
- [Async IO in Python](https://docs.python.org/3/library/asyncio.html)
- [Qwen Model Card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

---

## 📝 License

See `LICENSE` file.

---

## 🙋 Questions?

This is a teaching project! If something is unclear:
1. Read the comments in the code
2. Check the API docs at `/docs`
3. Ask your instructor

**Happy Learning!** 🚀
